from .data.data_samplers import build_pretraining_data_loader
from .data.gpt_dataset import build_train_datasets
from .initialize import initialize_megatron
from .model import GPTModel
from .optimizer.grad_scaler import DynamicGradScaler
from .optimizer.optimizer import DistributedOptimizer
from .optimizer.optimizer_param_scheduler import OptimizerParamScheduler
from asymfb import get_args, print_rank_0
from .parallel_state import _PARALLEL_STATE as ps
from .utils import get_param_groups
from apex.optimizers import FusedAdam as Adam
import torch
import time
from .schedule import Schedule
class Trainer:
    def __init__(self, forward_step_func):
        # Initialize distributed env and global variables
        initialize_megatron()
        # Initialize model
        self.model = GPTModel()
        self.model_iter = self.model.model
        # Initialize Optimizer
        args = get_args()
        grad_scaler = DynamicGradScaler(
                initial_scale=args.initial_loss_scale,
                min_scale=1,
                growth_factor=2.0,
                backoff_factor=0.5,
                growth_interval=1000,
                hysteresis=2)
        param_groups = get_param_groups(self.model_iter)
        optimizer_base = Adam(param_groups,
                         lr=args.lr,
                         weight_decay=args.weight_decay,
                         betas=(args.adam_beta1, args.adam_beta2),
                         eps=args.adam_eps)
        self.optimizer = DistributedOptimizer(
            optimizer_base,
            clip_grad=args.clip_grad,
            log_num_zeros_in_grad=False,
            params_have_main_grad=True,
            use_contiguous_buffers_in_local_ddp=True,
            fp16=True,
            bf16=False,
            params_dtype=args.params_dtype,
            grad_scaler=grad_scaler,
            models=self.model_iter
        )
        self.opt_param_scheduler = OptimizerParamScheduler(self.optimizer)
        # Get data iterator
        self.train_data_iterator \
            = self._build_train_data_iterators()
        
        self.core = Schedule(forward_step_func, 
                             self.train_data_iterator,
                             self.model_iter,
                             self.optimizer.scale_loss,
                             args.num_microbatches,
                             args.pipeline_model_parallel_size)

    def pretrain(self):
        from .utils import time_tracker_obj
        self.timetracker = time_tracker_obj
        self.timetracker.init(torch.distributed.get_rank())
        args = get_args()

        for model_module in self.model_iter:
            model_module.train()

        iteration = 0
        self.all_iter = args.train_iters

        while iteration < args.train_iters:
            self.time_start()
            # update_num_microbatches(args.consumed_train_samples)
            # args.curr_iteration = iteration
            self.timetracker.activate(iteration==1)
            self.train_step()
            iteration += 1
            # args.consumed_train_samples += mpu.get_data_parallel_world_size() * \
            #                             args.micro_batch_size * \
            #                             get_num_microbatches()
            torch.distributed.barrier()
            self.time_end()
            self.log(iteration)
        self.timetracker.report()
        return iteration
    
    def train_step(self):
        args = get_args()

        for partition in self.model_iter:
            partition.zero_grad_buffer()
        self.optimizer.zero_grad()

        self.timetracker.record('forward_backward_func')
        lossed_reduced = self.core.forward_backward_func()

        self.timetracker.record('reduce_model_grads')
        self.optimizer.reduce_model_grads()
        self.timetracker.record('optimizer_step')
        update_successful, grad_norm, num_zeros_in_grad = self.optimizer.step()
        assert update_successful
        self.timetracker.record('gather_model_params')
        self.optimizer.gather_model_params()
        increment = args.global_batch_size
        self.timetracker.end()
        self.opt_param_scheduler.step(increment=increment)

        #! delete
        # torch.cuda.empty_cache()

    def _build_train_data_iterators(self):

        args = get_args()

        # Build loaders.
        args.consumed_train_samples = args.iteration * args.global_batch_size
        if ps.is_rank_in_forward_and_backward0_ranks():

            train_samples = args.train_iters * args.global_batch_size

            # Build the datasets.
            train_ds = build_train_datasets(
                data_prefix=args.data_path,
                data_impl=args.data_impl,
                splits_string=args.split,
                train_valid_test_num_samples=train_samples,
                seq_length=args.seq_length,
                seed=args.seed,)
            print_rank_0("> finished creating GPT datasets ...")
            # Build dataloders.
            train_dataloader = build_pretraining_data_loader(train_ds, args.consumed_train_samples)
        else:
            train_dataloader = None
        # Build iterators.
        _remind_dl_type = 'single'

        if train_dataloader is not None:
            train_data_iterator = iter(train_dataloader)
        else:
            train_data_iterator = None

        return train_data_iterator


    def time_start(self):
        torch.distributed.barrier()
        self.time = time.time()
    def time_end(self):
        self.time = time.time() - self.time
    def log(self, iter):
        print_rank_0(f'==> iteration: {iter} | elapsed_time(ms): {self.time*1000.0:.1f} | max_mem_alloc: {torch.cuda.max_memory_allocated()/1024**2}')