import torch
import inspect
from .parallel_state import _PARALLEL_STATE as ps
from .communication import (
    send_forward,
    send_backward,
    recv_forward,
    recv_backward
)
from asymfb import get_global_mem_buffer as gbuf
from asymfb import get_args
import contextlib
from torch.nn.parallel.distributed import DistributedDataParallel as torchDDP
from .global_vars import set_first_postprocess, set_doing_pre_post_process
from .utils import get_attr_wrapped_model
import time
class Index:
    def __init__(self, n):
        self.n = n
        self.r = n
    def next(self):
        n = self.n
        self.n = n + 1
        return n
    def reset(self):
        self.n = self.r

class Schedule:
    def __init__(self, forward_step_func, data_iterator, model, grad_scaler, num_microbatches, num_split):
        args = get_args()
        self.forward_step_func = forward_step_func
        self.data_iterator = data_iterator
        self.model = model
        self.grad_scaler = grad_scaler
        self.num_microbatches = num_microbatches
        self.num_split = num_split # pipeline model parallel size
        self.tensor_buffer = {
            "preprocess" : [[None, None] for _ in range(self.num_microbatches)],
            "postprocess": []}
        self.main_shape = (args.seq_length, args.micro_batch_size, args.hidden_size)
        self.main_dtype = torch.float16
        self.attention_mask_shape = (1, 1, 2048, 2048)
        self.attention_mask_type = torch.bool
        self.call_map = {'main':[]}
        self.flush_call_map = True
        self.log_flag = False
        self.iteration = 0

        self.clean_call_map()
        
    def forward_backward_func(self):
        if isinstance(self.model, list):
            assert len(self.model) == 1, \
                "non-interleaved pipeline parallelism does not support model chunking"
            self.model = self.model[0]

        self.log_flag = False if self.iteration != 1 else True

        if ps.is_pipeline_first_stage():
            self.forward_backward_pipelining_with_split_at_first_stage()
        elif ps.is_pipeline_last_stage():
            self.forward_backward_pipelining_with_split_at_last_stage()
        else:
            self.forward_backward_pipelining_with_split_at_middle_stage()
        
        self.iteration += 1
        self.report()

    def forward_step_preprocess(self, index):
        self.record('start')
        set_doing_pre_post_process(True)
        output_tensor = self.forward_step_func.preprocess(self.data_iterator, self.model)
        set_doing_pre_post_process(False)
        output_tensor_detach = output_tensor.detach()
        output_tensor_detach.requires_grad = True
        self.tensor_buffer["preprocess"][index] = [None, output_tensor]
        self.record('end')
        return output_tensor_detach

    def forward_step_main(self, input_tensor, attention_mask=None):
        self.record('start')
        set_input_tensor = get_attr_wrapped_model(self.model, "set_input_tensor")
        set_input_tensor(input_tensor)

        output_tensor = self.forward_step_func.main_process(self.model, attention_mask)
        output_tensor_detach = output_tensor.detach()
        output_tensor_detach.requires_grad = True

        self.tensor_buffer["main"] = [input_tensor, output_tensor, None, None]

        self.record('end')
        return output_tensor_detach
    
    def forward_step_postprocess(self, input_tensor):
        self.record('start')
        set_doing_pre_post_process(True)
        output_tensor, loss_func = self.forward_step_func.postprocess(self.model, input_tensor)
        set_doing_pre_post_process(False)
        output_tensor = loss_func(output_tensor)
        loss, loss_reduced = output_tensor
        output_tensor = loss / self.num_microbatches
        self.tensor_buffer["postprocess"] = [input_tensor, output_tensor]
        self.record('end')
        return output_tensor
    

    def backward_step_one_stage(self,
                                input_tensor,
                                output_tensor,
                                output_tensor_grad):
        if input_tensor != None:
            input_tensor.retain_grad()
        if output_tensor_grad is None and self.grad_scaler is not None:
            output_tensor = self.grad_scaler(output_tensor)


        torch.autograd.backward(output_tensor, grad_tensors=output_tensor_grad)

        if input_tensor != None:
            input_tensor_grad = input_tensor.grad
        else:
            input_tensor_grad = None
        return input_tensor_grad

    def backward_step_preprocess(self, index, output_tensor_grad):
        if output_tensor_grad is None:
            output_tensor_grad = gbuf().get_tensor(None, torch.half, 'preprocess_grad')
        self.record('start')
        input_tensor = None
        output_tensor = self.tensor_buffer["preprocess"][index][1]
        set_doing_pre_post_process(True)
        input_tensor_grad = self.backward_step_one_stage(input_tensor, output_tensor, output_tensor_grad)
        set_doing_pre_post_process(False)
        self.tensor_buffer["preprocess"][index] = [None, None]
        self.record('end')
        return None

    def backward_step_main(self, output_tensor_grad):

        input_tensor = self.tensor_buffer["main"][0]
        output_tensor = self.tensor_buffer["main"][1]
        self.record('start')
        input_tensor_grad = self.backward_step_one_stage(input_tensor, output_tensor, output_tensor_grad)
        input_tensor.grad = None
        self.record('end')
        return input_tensor_grad

    def backward_step_postprocess(self, output_tensor_grad):
        self.record('start')
        input_tensor = self.tensor_buffer["postprocess"][0]
        output_tensor = self.tensor_buffer["postprocess"][1]
        set_doing_pre_post_process(True)
        input_tensor_grad = self.backward_step_one_stage(input_tensor, output_tensor, output_tensor_grad)
        set_doing_pre_post_process(False)
        self.record('end')
        return input_tensor_grad


    def forward_backward_pipelining_with_split_at_first_stage(
            self
        ):
        # Disable async grad reductions
        no_sync_func = contextlib.nullcontext
        no_sync_context = None
        def disable_grad_sync():
            nonlocal no_sync_context
            if no_sync_context is None:
                no_sync_context = no_sync_func()
                no_sync_context.__enter__()
        def enable_grad_sync():
            nonlocal no_sync_context
            if no_sync_context is not None:
                no_sync_context.__exit__(None, None, None)
                no_sync_context = None
        disable_grad_sync()

        # define some shape
        main_output_shape = self.main_shape
        main_dtype = self.main_dtype

        warmup_stage = self.num_split * 2 - 1

        index_f = Index(0)
        index_b = Index(0)

        # first warmup
        preprocess_output = self.forward_step_preprocess(index_f.next())
        if not ps.is_rank_in_split_forward():
            main_output = self.forward_step_main(preprocess_output)
            send_forward(main_output)
            # send_forward(self.forward_step_func.attention_mask)

        # warm up
        for i in range(warmup_stage - 1):
            preprocess_output = self.forward_step_preprocess(index_f.next())
            if ps.is_rank_in_split_forward():
                main_output = self.forward_step_main(preprocess_output)
                send_forward(main_output)
                # send_forward(self.forward_step_func.attention_mask)

        # steady
        for i in range(self.num_microbatches - warmup_stage):
            if not ps.is_rank_in_split_forward():
                main_output_grad = recv_backward(main_output_shape, main_dtype)
            preprocess_output = self.forward_step_preprocess(index_f.next())
            if ps.is_rank_in_split_forward():
                main_output = self.forward_step_main(preprocess_output)
                send_forward(main_output)
                # send_forward(self.forward_step_func.attention_mask)
                preprocess_output_grad = gbuf().get_zero_tensor_like(main_output)
            else:
                preprocess_output_grad = self.backward_step_main(main_output_grad)
            self.backward_step_preprocess(index_b.next(), preprocess_output_grad)

        # cool down
        for i in range(warmup_stage):
            if not ps.is_rank_in_split_forward():
                main_output_grad = recv_backward(main_output_shape, main_dtype)
                preprocess_output_grad = self.backward_step_main(main_output_grad)
            self.backward_step_preprocess(index_b.next(), preprocess_output_grad)
        
        # Launch any remaining grad reductions
        if no_sync_context is not None:
            enable_grad_sync()


    def forward_backward_pipelining_with_split_at_last_stage(
            self
        ):
        # Disable async grad reductions
        no_sync_func = contextlib.nullcontext
        no_sync_context = None
        def disable_grad_sync():
            nonlocal no_sync_context
            if no_sync_context is None:
                no_sync_context = no_sync_func()
                no_sync_context.__enter__()
        def enable_grad_sync():
            nonlocal no_sync_context
            if no_sync_context is not None:
                no_sync_context.__exit__(None, None, None)
                no_sync_context = None
        disable_grad_sync()

        # define some shape
        main_output_shape = self.main_shape
        main_dtype = self.main_dtype

        self.forward_step_func.ensure_initialized(self.data_iterator)

        # warm up
        if not ps.is_rank_in_split_forward():
            main_input = recv_forward(main_output_shape, main_dtype)
            # attention_mask = recv_forward(self.attention_mask_shape, self.attention_mask_type)
            main_output = self.forward_step_main(main_input)
        else:
            main_output = gbuf().get_zero_tensor(main_output_shape)
            main_output.requires_grad = True

        # first stage (postprocess data from backward device)
        set_first_postprocess(True)
        postprocess_output = self.forward_step_postprocess(main_output)
        main_output_grad = self.backward_step_postprocess(None)
        set_first_postprocess(False)
        if ps.is_rank_in_split_forward():
            main_input = recv_forward(main_output_shape, main_dtype)
            # attention_mask = recv_forward(self.attention_mask_shape, self.attention_mask_type)
            main_output = self.forward_step_main(main_input)
        else:
            main_output = gbuf().get_zero_tensor(main_output_shape)
            main_output.requires_grad = True
            last_main_output_grad = self.backward_step_main(main_output_grad)
            send_backward(last_main_output_grad)

        # steady (postprocess data from forward device)
        for i in range(self.num_microbatches - 2):
            if ps.is_rank_in_split_forward():
                main_input = recv_forward(main_output_shape, main_dtype)
            postprocess_output = self.forward_step_postprocess(main_output)
            main_output_grad = self.backward_step_postprocess(None)
            if ps.is_rank_in_split_forward():
                # main_input = recv_forward(main_output_shape, main_dtype)
                # attention_mask = recv_forward(self.attention_mask_shape, self.attention_mask_type)
                main_output = self.forward_step_main(main_input)
            else:
                main_output = gbuf().get_zero_tensor(main_output_shape)
                main_output.requires_grad = True
                last_main_output_grad = self.backward_step_main(main_output_grad)
                send_backward(last_main_output_grad)
    
        postprocess_output = self.forward_step_postprocess(main_output)
        main_output_grad = self.backward_step_postprocess(None)
        if not ps.is_rank_in_split_forward():
            last_main_output_grad = self.backward_step_main(main_output_grad)
            send_backward(last_main_output_grad)
        
        # Launch any remaining grad reductions
        if no_sync_context is not None:
            enable_grad_sync()
    
    def forward_backward_pipelining_with_split_at_middle_stage():
        pass

    def record(self, t):
        if self.log_flag == False:
            return
        frame = inspect.currentframe().f_back
        func_name = frame.f_code.co_name

        if t == 'start':
            self.prev_time = time.time()
            return

        if func_name in self.call_map.keys():
            self.call_map[func_name] += 1
            func_name_full = func_name+f'({self.call_map[func_name]})'
        else:
            self.call_map[func_name] = 0
            func_name_full = func_name+f'({self.call_map[func_name]})'
        
        self.call_map['main'].append((func_name_full, self.prev_time, time.time()))

        if self.flush_call_map == True:
            with open(f'./call_map_rank_{torch.distributed.get_rank()}.log', 'a') as f:
                f.write(func_name_full+'\n')
                f.flush()

    def clean_call_map(self):

        with open(f'./call_map_rank_{torch.distributed.get_rank()}.log', 'w') as f:
            f.write('')

    def report(self):
        if not self.log_flag:
            return
        with open(f'./timeline.{torch.distributed.get_rank()}.csv','w') as f:
            f.write('func_name, start, end\n')
            for item in self.call_map['main']:
                f.write(f'{item[0]}, {item[1]}, {item[2]}\n')
            f.flush()

