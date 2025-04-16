# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

# Parts of the code here are adapted from PyTorch
# repo: https://github.com/pytorch/pytorch

import contextlib

import torch
from torch import _C
from torch.cuda import _lazy_call, device as device_ctx_manager
from torch.utils.checkpoint import detach_variable

from megatron.core.parallel_state import (
    get_data_parallel_rank,
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_split_model_parallel_rank,
    get_split_model_parallel_group_cpu,
    get_split_model_parallel_backward_ranks,
    get_split_model_parallel_forward_ranks,
    get_micro_batch_size,
    is_rank_split_parallel_forward,
    is_rank_split_parallel_backward_0,
    get_global_memory_buffer,
)

from megatron.core.tensor_parallel.logging import do_log, store_mid_tensor, set_allow_store_mid_tensor
from megatron.core.tensor_parallel.random import _set_cuda_rng_state, get_cuda_rng_tracker
from .activation_agent import set_doing_recomputation, get_doing_recomputation

# from .utils import (
#     split_tensor_into_1d_equal_chunks,
#     gather_split_1d_tensor,
# )

from megatron.core.utils import safely_set_viewless_tensor_data

from .activation_agent import ActivationAgent, get_activation_agent, is_activationagent_warmup, get_weight_agent
import nvtx

one=1

def synchronize_rng_state(src2dst):
    rank = torch.distributed.get_rank()
    group = get_split_model_parallel_group_cpu()
    if src2dst == "B2F":
        if is_rank_split_parallel_forward():
            src_shared = get_split_model_parallel_backward_ranks()[0]
            cpu_rng_state = torch.get_rng_state()
            torch.distributed.recv(cpu_rng_state, src=src_shared, group=group)
            cuda_rng_state = torch.cuda.get_rng_state()
            torch.distributed.recv(cuda_rng_state, src=src_shared, group=group)
            cuda_rng_state_tracker_states = get_cuda_rng_tracker().get_states()
            for name in cuda_rng_state_tracker_states:
                buffer = cuda_rng_state_tracker_states[name]
                src = rank + 1+int(name[-1])
                torch.distributed.recv(buffer, src=src, group=group)
                cuda_rng_state_tracker_states[name] = buffer
            torch.set_rng_state(cpu_rng_state)
            torch.cuda.set_rng_state(cuda_rng_state)
            get_cuda_rng_tracker().set_states(cuda_rng_state_tracker_states)
        else:
            dst_rank = get_split_model_parallel_forward_ranks()[0]
            if is_rank_split_parallel_backward_0():
                cpu_rng_state = torch.get_rng_state()
                torch.distributed.send(cpu_rng_state, dst=dst_rank, group=group)
                cuda_rng_state = torch.cuda.get_rng_state()
                torch.distributed.send(cuda_rng_state, dst=dst_rank, group=group)
            cuda_rng_state_tracker_states = get_cuda_rng_tracker().get_states()
            for name in cuda_rng_state_tracker_states:
                # only done once
                if int(name[-1]) != rank-1:
                    continue
                buffer = cuda_rng_state_tracker_states[name]
                torch.distributed.send(buffer, dst=dst_rank, group=group)
    else:
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state()
        src_rank = get_split_model_parallel_forward_ranks()[0]
        torch.distributed.broadcast(cpu_rng_state, src=src_rank, group=group)
        torch.distributed.broadcast(cuda_rng_state, src=src_rank, group=group)
        if not is_rank_split_parallel_forward():
            torch.set_rng_state(cpu_rng_state)
            torch.cuda.set_rng_state(cuda_rng_state)
        cuda_rng_state_tracker_states = get_cuda_rng_tracker().get_states()
        if is_rank_split_parallel_forward():
            for name in cuda_rng_state_tracker_states:
                buffer = cuda_rng_state_tracker_states[name]
                dst = rank + 1+int(name[-1])
                torch.distributed.send(buffer, dst=dst, group=group)
        else:
            src_rank = get_split_model_parallel_forward_ranks()[0]
            for name in cuda_rng_state_tracker_states:
                # only done once
                if int(name[-1]) != rank-1:
                    continue
                buffer = cuda_rng_state_tracker_states[name]
                torch.distributed.recv(buffer, src=src_rank, group=group)
                cuda_rng_state_tracker_states[name] = buffer
            get_cuda_rng_tracker().set_states(cuda_rng_state_tracker_states)

def print00(msg):
    if get_split_model_parallel_rank()==0:
        print(msg,flush=True)
def print1(msg):
    if get_split_model_parallel_rank()==1:
        print(msg,flush=True)
class SplitCheckpointFunction(torch.autograd.Function):
    """This function is adapted from torch.utils.checkpoint with
       two main changes:
           1) torch.cuda.set_rng_state is replaced with `_set_cuda_rng_state`
           2) the states in the model parallel tracker are also properly
              tracked/set/reset.
    """
    @staticmethod
    @nvtx.annotate("ckpt-forward", color="red")
    def forward(ctx, run_function, distribute_saved_activations, *args):
        if len(get_split_model_parallel_forward_ranks()) == 2:
            batch = get_micro_batch_size()/2 if get_split_model_parallel_rank() in get_split_model_parallel_forward_ranks() else get_micro_batch_size()
            assert args[0].shape[1] == batch, f"batch should be {batch}, but sbh is {args[0].shape}"
        assert not distribute_saved_activations, "this is not taken into consideration yet"
        ctx.run_function = run_function
        ctx.distribute_saved_activations \
            = distribute_saved_activations
        global one
        fwd_cpu_rng_state = torch.get_rng_state()
        fwd_cuda_rng_state = torch.cuda.get_rng_state()
        fwd_cuda_rng_state_tracker = get_cuda_rng_tracker().get_states()
        def print0(msg):

            if get_split_model_parallel_rank()==0:
                
                # if one > -1 and one < 20 :
                print(f"one: {one}")
                print(msg, flush=True)
        # Synchronize weight
        print0("forward begin")
        print0("schedule_bucket")
        get_weight_agent().schedule_bucket()

        # Copy the rng states.
        activation_agent = get_activation_agent()
        print0("next ckpt bucket")
        activation_agent.next_checkpoint_bucket(forward=True)

        fwd_cpu_rng_state_num = activation_agent.add_tensor_buffer_like("fwd_cpu_rng_state", fwd_cpu_rng_state)
        fwd_cuda_rng_state_num = activation_agent.add_tensor_buffer_like("fwd_cuda_rng_state", fwd_cuda_rng_state)
        fwd_cuda_rng_state_tracker_num = activation_agent.add_tensor_buffer_like("fwd_cuda_rng_state_tracker", fwd_cuda_rng_state_tracker)
        ctx.num_dict = {"fwd_cpu_rng_state": fwd_cpu_rng_state_num, 
                        "fwd_cuda_rng_state": fwd_cuda_rng_state_num, 
                        "fwd_cuda_rng_state_tracker": fwd_cuda_rng_state_tracker_num}

        print0("set tensor rng")
        activation_agent.set_tensor(ctx.num_dict["fwd_cpu_rng_state"], fwd_cpu_rng_state)
        print0(f"set tensor inner assist: fwd_cpu_rng_state id{ctx.num_dict['fwd_cpu_rng_state']}, shape:{fwd_cpu_rng_state.shape}")
        activation_agent.set_tensor(ctx.num_dict["fwd_cuda_rng_state"], fwd_cuda_rng_state)
        print0(f"set tensor inner assist: fwd_cuda_rng_state id{ctx.num_dict['fwd_cuda_rng_state']}, shape:{fwd_cuda_rng_state.shape}")
        activation_agent.set_tensor(ctx.num_dict["fwd_cuda_rng_state_tracker"], fwd_cuda_rng_state_tracker)
        print0(f"set tensor inner assist: fwd_cuda_rng_state_tracker id{ctx.num_dict['fwd_cuda_rng_state_tracker']}, shape:{fwd_cuda_rng_state_tracker}")


        print0("run forward")
        with torch.no_grad():
            outputs = run_function(*args)

        #@audit-print
        set_allow_store_mid_tensor(True)
        store_mid_tensor("forward_input", args[0], data_category="io")
        store_mid_tensor("forward_output", outputs, data_category="io")
        set_allow_store_mid_tensor(False)
        # Divide hidden states across model parallel group and only keep
        # the chunk corresponding to the current rank.
        if distribute_saved_activations:
            #! currently disable this.
            assert 0
            # ctx.input_0_shape = args[0].data.shape
            # safely_set_viewless_tensor_data(
            #     args[0],
            #     split_tensor_into_1d_equal_chunks(args[0].data, new_buffer=True))

        # Store everything.
        # ctx.arg_list_without_tensor = list(map(lambda x: None if isinstance(x, torch.Tensor) else x, args))
        ctx.num_dict["args"] = []
        ctx.req_grad = []
        def tensor_need_deallocate(arg):
            is_tensor = isinstance(arg, torch.Tensor)
            if is_tensor:
                if arg.dtype == torch.float16 or \
                       arg.dtype == torch.float32 or \
                       arg.dtype == torch.float64:
                    if arg.requires_grad != True:
                        return False
                    else:
                        return True
            return False

        ctx.arg_list_without_tensor = list(map(lambda x: None if tensor_need_deallocate(x) else x, args))
        print0("set tensor args")
        for arg_index, arg in enumerate(args):
            if tensor_need_deallocate(arg):
                arg_name = activation_agent.add_tensor_buffer_like(str(arg_index), arg)
                ctx.num_dict["args"].append(arg_name)
                ctx.req_grad.append(arg.requires_grad)
                if get_split_model_parallel_rank()==0:
                    print(f"args here:{one}")
                    print0(f"set tensor inner assist: ckpt forward id{arg_name}, shape:{arg.shape}")
                activation_agent.set_tensor(arg_name, arg)
            else:
                ctx.num_dict["args"].append(None)
                ctx.req_grad.append(False)
 
        print0(f"forward end: {ctx.num_dict['args']}")
        do_log(get_split_model_parallel_rank(), "splitCheckpointFunction args name: " + str(ctx.num_dict["args"]))
        if get_split_model_parallel_rank()==0:
            one += 1
        return outputs

    @staticmethod
    def backward(ctx, *args):
        assert not ctx.distribute_saved_activations, "this is not taken into consideration yet"
        if not torch.autograd._is_checkpoint_valid():
            raise RuntimeError("Checkpointing is not compatible with .grad(), "
                               "please use .backward() if possible")
        # Synchronize weight
        get_weight_agent().schedule_bucket()
        # fetch activation value from local or remote
        activation_agent = get_activation_agent()
        arg_name_list = ctx.num_dict["args"]
        inputs = ctx.arg_list_without_tensor.copy()
        print1("backward begin")
        for arg_index, arg_name in enumerate(arg_name_list):
            if arg_name == None:
                # this arg is not a tensor. inputs get it from ctx.arg_list_without_tensor.
                continue
            # this arg is a tensor. inputs get it from somewhere else, namely activation_agent.
            arg_name = arg_name_list[arg_index]
            arg = activation_agent.remote_get_tensor(arg_name)
            inputs[arg_index] = arg
        inputs = tuple(inputs)

        print1("backward remote get tensor")
        #@audit-print
        set_allow_store_mid_tensor(True)
        store_mid_tensor("backward_input", inputs[0], data_category="io")
        store_mid_tensor("backward_output_grad", args[0], data_category="io")
        if ctx.distribute_saved_activations:
            #! temporarily disable this
            assert 0
            # safely_set_viewless_tensor_data(
            #     inputs[0],
            #     gather_split_1d_tensor(inputs[0].data).view(ctx.input_0_shape))

        # Store the current states.
        bwd_cpu_rng_state = torch.get_rng_state()
        bwd_cuda_rng_state = torch.cuda.get_rng_state()
        bwd_cuda_rng_state_tracker = get_cuda_rng_tracker().get_states()

        # Set the states to what it used to be before the forward pass.
        fwd_cpu_rng_state = activation_agent.remote_get_tensor(ctx.num_dict["fwd_cpu_rng_state"])
        fwd_cuda_rng_state = activation_agent.remote_get_tensor(ctx.num_dict["fwd_cuda_rng_state"])
        fwd_cuda_rng_state_tracker = activation_agent.remote_get_tensor(ctx.num_dict["fwd_cuda_rng_state_tracker"])
        torch.set_rng_state(fwd_cpu_rng_state)
        _set_cuda_rng_state(fwd_cuda_rng_state)
        get_cuda_rng_tracker().set_states(fwd_cuda_rng_state_tracker)

        # Compute the forward pass.
        for (inp, req_grad) in zip(inputs, ctx.req_grad):
            if req_grad:
                inp.requires_grad = True
        detached_inputs = detach_variable(inputs)
        with torch.enable_grad():
            with nvtx.annotate("ckpt-recompute", color="orange"):
                set_doing_recomputation(True)
                outputs = ctx.run_function(*detached_inputs)
                set_doing_recomputation(False)
        print1("backward recompute end")

        # Set the states back to what it was at the start of this function.
        torch.set_rng_state(bwd_cpu_rng_state)
        _set_cuda_rng_state(bwd_cuda_rng_state)
        get_cuda_rng_tracker().set_states(bwd_cuda_rng_state_tracker)

        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        with nvtx.annotate("ckpt-backward", color="green"):
            torch.autograd.backward(outputs, args, retain_graph=False)
        grads = tuple(inp.grad if isinstance(inp, torch.Tensor) else inp
                      for inp in detached_inputs)
        print1("backward main end")

        #@audit-print
        store_mid_tensor("backward_output", outputs[0], data_category="io")
        store_mid_tensor("backward_input_grad", grads[0], data_category="io")
        set_allow_store_mid_tensor(False)
        print1("backward abandon bucket")
        activation_agent.abandon_this_bucket()
        print1("backward next ckpt bucket")
        activation_agent.next_checkpoint_bucket(forward=False)
        print1("backward end")
        return (None, None) + grads

def checkpoint(function, distribute_saved_activations, *args):
    """Checkpoint a model or part of the model.
    This has been directly copied from torch.utils.checkpoint."""
    return SplitCheckpointFunction.apply(function,
                                    distribute_saved_activations, *args)
