# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

# Parts of the code here are adapted from PyTorch
# repo: https://github.com/pytorch/pytorch

import contextlib

import torch
from torch import _C
from torch.cuda import _lazy_call, device as device_ctx_manager
from torch.utils.checkpoint import detach_variable
from .comm_agent import _do_log
from megatron.core.parallel_state import (
    get_data_parallel_rank,
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_rank,
    get_split_model_parallel_world_size,
    get_split_model_parallel_rank,
    get_split_model_parallel_group_cpu,
    get_split_model_parallel_backward_ranks,
    get_split_model_parallel_forward_ranks,
    get_micro_batch_size,
    is_rank_split_parallel_forward_0,
    is_rank_in_split_forward_ranks,
    is_rank_in_split_backward_ranks,
    is_rank_split_parallel_backward_0,
    get_global_memory_buffer,
    get_split_model_parallel_group
)

from megatron.core.tensor_parallel.logging import do_log, store_mid_tensor
from megatron.core.tensor_parallel.random import _set_cuda_rng_state, get_cuda_rng_tracker
from .activation_agent import set_doing_recomputation, get_doing_recomputation

# from .utils import (
#     split_tensor_into_1d_equal_chunks,
#     gather_split_1d_tensor,
# )

from megatron.core.utils import safely_set_viewless_tensor_data

from .activation_agent import ActivationAgent, get_activation_agent, is_activationagent_warmup, get_weight_agent, get_async_comm_agent
import nvtx

def synchronize_rng_state(src2dst):
    rank = torch.distributed.get_rank()
    group = get_split_model_parallel_group_cpu()
    split_chunk_size = int(get_split_model_parallel_world_size() / 4)
    if src2dst == "B2F":
        if is_rank_in_split_forward_ranks():
            src_shared = get_split_model_parallel_backward_ranks()[0]
            cpu_rng_state = torch.get_rng_state()
            torch.distributed.recv(cpu_rng_state, src=src_shared, group=group)
            cuda_rng_state = torch.cuda.get_rng_state()
            torch.distributed.recv(cuda_rng_state, src=src_shared, group=group)
            cuda_rng_state_tracker_states = get_cuda_rng_tracker().get_states()
            for name in cuda_rng_state_tracker_states:
                buffer = cuda_rng_state_tracker_states[name]
                src = split_chunk_size + int(name[-1])
                src = src + (rank//8)*8
                torch.distributed.recv(buffer, src=src, group=group)
                cuda_rng_state_tracker_states[name] = buffer
            torch.set_rng_state(cpu_rng_state)
            torch.cuda.set_rng_state(cuda_rng_state)
            get_cuda_rng_tracker().set_states(cuda_rng_state_tracker_states)
        else:
            dst_ranks = get_split_model_parallel_forward_ranks()
            if is_rank_split_parallel_backward_0():
                cpu_rng_state = torch.get_rng_state()
                cuda_rng_state = torch.cuda.get_rng_state()
                for r in dst_ranks:
                    torch.distributed.send(cpu_rng_state, dst=r, group=group)
                    torch.distributed.send(cuda_rng_state, dst=r, group=group)
            cuda_rng_state_tracker_states = get_cuda_rng_tracker().get_states()
            for name in cuda_rng_state_tracker_states:
                # only done once
                if int(name[-1]) != rank - split_chunk_size:
                    continue
                buffer = cuda_rng_state_tracker_states[name]
                for r in dst_ranks:
                    torch.distributed.send(buffer, dst=r, group=group)
    else:
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state()
        src_rank = get_split_model_parallel_forward_ranks()[0]
        torch.distributed.broadcast(cpu_rng_state, src=src_rank, group=group)
        torch.distributed.broadcast(cuda_rng_state, src=src_rank, group=group)
        if not is_rank_split_parallel_forward_0():
            torch.set_rng_state(cpu_rng_state)
            torch.cuda.set_rng_state(cuda_rng_state)
        cuda_rng_state_tracker_states = get_cuda_rng_tracker().get_states()
        if is_rank_split_parallel_forward_0():
            for name in cuda_rng_state_tracker_states:
                buffer = cuda_rng_state_tracker_states[name]
                dst = split_chunk_size + int(name[-1])
                if split_chunk_size == 2:
                    torch.distributed.send(buffer, dst=1, group=group)
                torch.distributed.send(buffer, dst=dst, group=group)
        elif is_rank_in_split_forward_ranks():
            for name in cuda_rng_state_tracker_states:
                buffer = cuda_rng_state_tracker_states[name]
                torch.distributed.recv(buffer, src=src_rank, group=group)
                cuda_rng_state_tracker_states[name] = buffer
            get_cuda_rng_tracker().set_states(cuda_rng_state_tracker_states)
        else:
            for name in cuda_rng_state_tracker_states:
                # only done once
                if int(name[-1]) != rank - split_chunk_size:
                    continue
                buffer = cuda_rng_state_tracker_states[name]
                torch.distributed.recv(buffer, src=src_rank, group=group)
                cuda_rng_state_tracker_states[name] = buffer
            get_cuda_rng_tracker().set_states(cuda_rng_state_tracker_states)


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
        _do_log("start forward main")
        if get_split_model_parallel_world_size() == 8:
            batch = get_micro_batch_size()/2 if get_split_model_parallel_rank() in get_split_model_parallel_forward_ranks() else get_micro_batch_size()
            assert args[0].shape[1] == batch, f"batch should be {batch}, but sbh is {args[0].shape}"
        assert not distribute_saved_activations, "this is not taken into consideration yet"
        ctx.run_function = run_function
        ctx.distribute_saved_activations \
            = distribute_saved_activations

        fwd_cpu_rng_state = torch.get_rng_state()
        fwd_cuda_rng_state = torch.cuda.get_rng_state()
        fwd_cuda_rng_state_tracker = get_cuda_rng_tracker().get_states()

        # Synchronize weight
        get_weight_agent().schedule_bucket()

        # Copy the rng states.
        activation_agent = get_activation_agent()
        activation_agent.next_checkpoint_bucket(forward=True)
        if activation_agent.is_backward_activation_agent:
            activation_agent.save_rng(fwd_cpu_rng_state, fwd_cuda_rng_state, fwd_cuda_rng_state_tracker)

        fwd_cpu_rng_state_num = activation_agent.add_tensor_buffer_like("fwd_cpu_rng_state", fwd_cpu_rng_state)
        fwd_cuda_rng_state_num = activation_agent.add_tensor_buffer_like("fwd_cuda_rng_state", fwd_cuda_rng_state)
        fwd_cuda_rng_state_tracker_num = activation_agent.add_tensor_buffer_like("fwd_cuda_rng_state_tracker", fwd_cuda_rng_state_tracker)

        if is_rank_in_split_backward_ranks():
            activation_agent.record_rng_keys(fwd_cuda_rng_state_tracker.keys())
        ctx.num_dict = {"fwd_cpu_rng_state": fwd_cpu_rng_state_num, 
                        "fwd_cuda_rng_state": fwd_cuda_rng_state_num, 
                        "fwd_cuda_rng_state_tracker": fwd_cuda_rng_state_tracker_num}

        activation_agent.set_tensor(ctx.num_dict["fwd_cpu_rng_state"], fwd_cpu_rng_state)
        activation_agent.set_tensor(ctx.num_dict["fwd_cuda_rng_state"], fwd_cuda_rng_state)
        activation_agent.set_tensor(ctx.num_dict["fwd_cuda_rng_state_tracker"], fwd_cuda_rng_state_tracker)

        rank = get_split_model_parallel_rank()
        store_mid_tensor(fwd_cpu_rng_state,  "forward_rng_cpu_before", data_category="rng")
        store_mid_tensor(fwd_cuda_rng_state, "forward_rng_gpu_before", data_category="rng")
        for name, r in fwd_cuda_rng_state_tracker.items():
            store_mid_tensor(r, f"forward_rng_{name}_before", data_category="rng")

        with torch.no_grad():
            outputs = run_function(*args)
        _do_log("end forward main function")
        # [wqq] debug
        rank = get_split_model_parallel_rank()
        store_mid_tensor(fwd_cpu_rng_state,  "forward_rng_cpu_after", data_category="rng")
        store_mid_tensor(fwd_cuda_rng_state, "forward_rng_gpu_after", data_category="rng")
        for name, r in fwd_cuda_rng_state_tracker.items():
            store_mid_tensor(r,  f"forward_rng_{name}_after", data_category="rng")
        if get_split_model_parallel_world_size() == 8:
            if rank == 0 or rank == 1 or rank == 2:
                store_mid_tensor(outputs, "forward_output", data_category="output")
        if get_split_model_parallel_world_size() == 4:
            if rank == 0 or rank == 1 or rank == 2:
                store_mid_tensor(outputs, "forward_output", data_category="output")

        #@audit-print
        store_mid_tensor("forward_input", args[0], data_category="io")
        store_mid_tensor("forward_output", outputs, data_category="io")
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
        n = 0
        for arg_index, arg in enumerate(args):
            if tensor_need_deallocate(arg):
                n += 1
                assert n == 1
                arg_name = activation_agent.add_tensor_buffer_like(str(arg_index), arg)
                ctx.num_dict["args"].append(arg_name)
                ctx.req_grad.append(arg.requires_grad)
                activation_agent.set_tensor(arg_name, arg)
                _do_log("start async send at backward rank no check last forward")
                acg = get_async_comm_agent()
                if activation_agent.do_memory_optimize:
                # if activation_agent.do_memory_optimize and not activation_agent._last_forward():
                    rank = torch.distributed.get_rank()
                    if rank%8 == 2 or rank%8 == 3:
                        dst = (rank // 8) * 8 + (rank % 8) - 2
                        _do_log("start async send at backward rank")
                        acg.add("send", arg, dst=dst, group=get_split_model_parallel_group())
                        #TODO maybe need to wait 'implict_set_tensor'

                rank = get_split_model_parallel_rank()
                if get_split_model_parallel_world_size() == 8:
                    if rank == 0 or rank == 1 or rank == 2:
                        store_mid_tensor(arg, "forward_input", data_category="output")
                if get_split_model_parallel_world_size() == 4:
                    if rank == 0 or rank == 1 or rank == 2:
                        store_mid_tensor(arg, "forward_input", data_category="output")
            else:
                ctx.num_dict["args"].append(None)
                ctx.req_grad.append(False)

        do_log(get_split_model_parallel_rank(), "splitCheckpointFunction args name: " + str(ctx.num_dict["args"]))

        return outputs

    @staticmethod
    def backward(ctx, *args):
        _do_log("start backward main")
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
        # _do_log(f"{inputs}")
        # _do_log(f"{ctx.req_grad}")
        for arg_index, arg_name in enumerate(arg_name_list):
            if arg_name == None:
                # this arg is not a tensor. inputs get it from ctx.arg_list_without_tensor.
                continue
            # this arg is a tensor. inputs get it from somewhere else, namely activation_agent.
            arg_name = arg_name_list[arg_index]
            arg = activation_agent.m_remote_get_tensor(0,(arg_name, str(arg_index)))
            assert arg.requires_grad == False
            inputs[arg_index] = arg
        inputs = tuple(inputs)

        # _do_log(f"{inputs}")
        # _do_log(f"{ctx.req_grad}")
        #@audit-print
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
        activation_agent.try_get_rng()
        fwd_cpu_rng_state = activation_agent.m_remote_get_tensor(1,(ctx.num_dict["fwd_cpu_rng_state"],"fwd_cpu_rng_state"))
        fwd_cuda_rng_state = activation_agent.m_remote_get_tensor(2,(ctx.num_dict["fwd_cuda_rng_state"],"fwd_cuda_rng_state"))
        fwd_cuda_rng_state_tracker = activation_agent.m_remote_get_tensor(3,(ctx.num_dict["fwd_cuda_rng_state_tracker"],"fwd_cuda_rng_state_tracker"))
        torch.set_rng_state(fwd_cpu_rng_state)
        _set_cuda_rng_state(fwd_cuda_rng_state)
        get_cuda_rng_tracker().set_states(fwd_cuda_rng_state_tracker)


        rank = get_split_model_parallel_rank()
        store_mid_tensor(fwd_cpu_rng_state,  "recompute_rng_cpu_before", data_category="rng")
        store_mid_tensor(fwd_cuda_rng_state, "recompute_rng_gpu_before", data_category="rng")
        for name, r in fwd_cuda_rng_state_tracker.items():
            store_mid_tensor(r, f"recompute_rng_{name}_before", data_category="rng")
        if rank == 0 or rank == 1 or rank == 2:
            store_mid_tensor(inputs[0], "recompute_input", data_category="output")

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

        # [wqq] debug
        rank = get_split_model_parallel_rank()
        store_mid_tensor(fwd_cpu_rng_state,  "recompute_rng_cpu_after", data_category="rng")
        store_mid_tensor(fwd_cuda_rng_state, "recompute_rng_gpu_after", data_category="rng")
        for name, r in fwd_cuda_rng_state_tracker.items():
            store_mid_tensor(r, f"recompute_rng_{name}_after", data_category="rng")
        if rank == 0 or rank == 1 or rank == 2:
            store_mid_tensor(outputs, "recompute_output", data_category="output")
    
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
        # activation_agent.wait_last_schedule()
        activation_agent.abandon_this_bucket()
        activation_agent.next_checkpoint_bucket(forward=False)
        _do_log("end backward main function")
        return (None, None) + grads

def checkpoint(function, distribute_saved_activations, *args):
    """Checkpoint a model or part of the model.
    This has been directly copied from torch.utils.checkpoint."""
    return SplitCheckpointFunction.apply(function,
                                    distribute_saved_activations, *args)
