
import torch

from .parallel_state import _PARALLEL_STATE as ps

from .utils import split_tensor_along_last_dim
from .global_vars import get_doing_recomputation, get_doing_pre_post_process
from asymfb import get_global_mem_buffer as gbuf
def _reduce(input_):
    """All-reduce the input tensor across model parallel group."""
    # r = torch.distributed.get_rank()
    # if r==5:
    #     print(f'[wqq] rank 4 ws: {torch.distributed.get_world_size(ps.get_tensor_model_parallel_group())}', flush=True)
    # All-reduce.
    torch.distributed.all_reduce(input_, group=ps.get_tensor_model_parallel_group())

    return input_


def _split_along_last_dim(input_):
    """Split the tensor along its last dimension and keep the
    corresponding slice."""

    world_size = ps.get_tensor_model_parallel_world_size()
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    # Split along last dimension.
    input_list = split_tensor_along_last_dim(input_, world_size)

    # Note: torch.split does not create contiguous tensors by default.
    rank = ps.get_tensor_model_parallel_rank()
    output = input_list[rank].contiguous()

    return output


def _split_along_first_dim(input_):
    """Split the tensor along its first dimension and keep the
    corresponding slice."""

    world_size = ps.get_tensor_model_parallel_world_size()
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    # Split along first dimension.
    dim_size = input_.size()[0]
    assert dim_size % world_size == 0, \
        "First dimension of the tensor should be divisible by tensor parallel size"
    local_dim_size = dim_size // world_size
    rank = ps.get_tensor_model_parallel_rank()
    dim_offset = rank * local_dim_size

    output = input_[dim_offset:dim_offset+local_dim_size].contiguous()

    return output


def _gather_along_last_dim(input_):
    """Gather tensors and concatinate along the last dimension."""

    world_size = ps.get_tensor_model_parallel_world_size()
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    # Size and dimension.
    last_dim = input_.dim() - 1
    rank = ps.get_tensor_model_parallel_rank()

    tensor_list = [torch.empty_like(input_) for _ in range(world_size)]
    tensor_list[rank] = input_
    torch.distributed.all_gather(tensor_list, input_, group=ps.get_tensor_model_parallel_group())

    # Note: torch.cat already creates a contiguous tensor.
    output = torch.cat(tensor_list, dim=last_dim).contiguous()

    return output


def _gather_along_first_dim(input_):
    """Gather tensors and concatinate along the first dimension."""

    world_size = ps.get_tensor_model_parallel_world_size()
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    dim_size = list(input_.size())
    dim_size[0] = dim_size[0] * world_size

    output = torch.empty(dim_size, dtype=input_.dtype,
                         device=torch.cuda.current_device())
    torch.distributed._all_gather_base(output, input_.contiguous(),
                                       group=ps.get_tensor_model_parallel_group())

    return output

def _reduce_scatter_along_first_dim(input_):
    """Reduce-scatter the input tensor across model parallel group."""
    world_size = ps.get_tensor_model_parallel_world_size()
    # Bypass the function if we are using only 1 GPU.
    if world_size == 1:
        return input_

    dim_size = list(input_.size())
    assert dim_size[0] % world_size == 0, \
        "First dimension of the tensor should be divisible by tensor parallel size"
    
    dim_size[0] = dim_size[0] // world_size
   
    output = torch.empty(dim_size, dtype=input_.dtype,
                         device=torch.cuda.current_device())
    torch.distributed._reduce_scatter_base(output, input_.contiguous(), 
                                           group=ps.get_tensor_model_parallel_group())
    return output


class _CopyToModelParallelRegion(torch.autograd.Function):
    """Pass the input to the model parallel region."""

    @staticmethod
    def symbolic(graph, input_):
        return input_
    
    @staticmethod
    def forward(ctx, input_):
        return input_

    @staticmethod
    def backward(ctx, grad_output):
        return _reduce(grad_output)


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    """All-reduce the input from the model parallel region."""

    @staticmethod
    def symbolic(graph, input_):
        return _reduce(input_)
    
    @staticmethod
    def forward(ctx, input_):

        if not get_doing_recomputation():
            # if is really doing forward, do _reduce, and set value to activation agent
            result = _reduce(input_)
            gbuf().set_tensor("reduce", result)
        else:
            # if is doing recopstation, don't do _reduce. Instead, directly get result from activation agent
            result = gbuf().get_tensor_remote(1)

        return result

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output

class _MimicReduceFromModelParallelRegion(torch.autograd.Function):
    """mimic all-reduce the input from the model parallel region for split model parallel."""

    @staticmethod
    def symbolic(graph, input_):
        return _reduce(input_)
    
    @staticmethod
    def forward(ctx, input_):
        if not get_doing_recomputation():
            # if is really doing forward, do _reduce, and set value to activation agent
            result = input_
            gbuf().set_tensor("reduce", result)
        else:
            # if is doing recopstation, don't do _reduce. Instead, directly get result from activation agent
            assert 0
        return result

    @staticmethod
    def backward(ctx, grad_output):
        assert 0
        return grad_output

class _BroadcastToModelParallelRegion(torch.autograd.Function):
    """Broadcast the input from one device to all other devices."""

    @staticmethod
    def symbolic(graph, input_):
        return _reduce(input_)

    @staticmethod
    def forward(ctx, input_, broadcast_on_forward=True):
        # r = torch.distributed.get_rank()
        # if r==5:
        #     print(f'[wqq] rank 4 doing broadcast forward', flush=True)
        ctx.broadcast_on_forward = broadcast_on_forward
        if broadcast_on_forward:
            if not ps.is_rank_lm_output_master():
                with torch.no_grad():
                    input_.zero_()
        output = _reduce(input_)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # r = torch.distributed.get_rank()
        # if r==5:
        #     print(f'[wqq] rank 4 doing broadcast backward', flush=True)
        permute = False
        if not grad_output.is_contiguous():
            if grad_output.permute(1,0,2).is_contiguous():
                grad_output = grad_output.permute(1,0,2)
                permute = True
            else:
                print("cloning grad_output of broadcasting to contiguous region.")
                grad_output = grad_output.contiguous()
        broadcast_on_forward = ctx.broadcast_on_forward
        if not broadcast_on_forward:
            if not ps.is_rank_lm_output_master(backward=True):
                with torch.no_grad():
                    grad_output.zero_()
        grad_input = _reduce(grad_output)
        if not permute:
            return grad_input, None
        else:
            return grad_input.permute(1,0,2), None


class _ScatterToModelParallelRegion(torch.autograd.Function):
    """Split the input and keep only the corresponding chuck to the rank."""

    @staticmethod
    def symbolic(graph, input_):
        return _split_along_last_dim(input_)

    @staticmethod
    def forward(ctx, input_):
        return _split_along_last_dim(input_)

    @staticmethod
    def backward(ctx, grad_output):
        return _gather_along_last_dim(grad_output)


class _GatherFromModelParallelRegion(torch.autograd.Function):
    """Gather the input from model parallel region and concatinate."""

    @staticmethod
    def symbolic(graph, input_):
        return _gather_along_last_dim(input_)
    
    @staticmethod
    def forward(ctx, input_):
        return _gather_along_last_dim(input_)

    @staticmethod
    def backward(ctx, grad_output):
        return _split_along_last_dim(grad_output)


class _ScatterToSequenceParallelRegion(torch.autograd.Function):
    """Split the input and keep only the corresponding chuck to the rank."""

    @staticmethod
    def symbolic(graph, input_):
        return _split_along_first_dim(input_)

    @staticmethod
    def forward(ctx, input_):
        return _split_along_first_dim(input_)

    @staticmethod
    def backward(ctx, grad_output):
        return _gather_along_first_dim(grad_output)


class _GatherFromSequenceParallelRegion(torch.autograd.Function):
    """Gather the input from sequence parallel region and concatinate.""" 

    @staticmethod
    def symbolic(graph, input_, tensor_parallel_output_grad=True):
        return _gather_along_first_dim(input_)
    
    @staticmethod
    def forward(ctx, input_, tensor_parallel_output_grad=True):
        ctx.tensor_parallel_output_grad = tensor_parallel_output_grad
        return _gather_along_first_dim(input_)

    @staticmethod
    def backward(ctx, grad_output):
        tensor_parallel_output_grad = ctx.tensor_parallel_output_grad

        # If the copstation graph after the gather operation is
        # in the tensor parallel mode, output gradients need to reduce 
        # scattered and whereas if the copstation is duplicated, 
        # output gradients need to be scattered.
        if tensor_parallel_output_grad:
            return _reduce_scatter_along_first_dim(grad_output), None
        else:
            return _split_along_first_dim(grad_output), None


class _ReduceScatterToSequenceParallelRegion(torch.autograd.Function):
    """Reduce scatter the input from the model parallel region."""

    @staticmethod
    def symbolic(graph, input_):
        return _reduce_scatter_along_first_dim(input_)
    
    @staticmethod
    def forward(ctx, input_):
        return _reduce_scatter_along_first_dim(input_)

    @staticmethod
    def backward(ctx, grad_output):
        return _gather_along_first_dim(grad_output)


# -----------------
# Helper functions.
# -----------------

def copy_to_tensor_model_parallel_region(input_):
    return _CopyToModelParallelRegion.apply(input_)


def reduce_from_tensor_model_parallel_region(input_):
    return _ReduceFromModelParallelRegion.apply(input_)

def mimic_reduce_from_tensor_model_parallel_region(input_):
    return _MimicReduceFromModelParallelRegion.apply(input_)

def broadcast_to_tensor_model_parallel_region(input_, broadcast_on_forward=True):
    return _BroadcastToModelParallelRegion.apply(input_, broadcast_on_forward)
    

def scatter_to_tensor_model_parallel_region(input_):
    return _ScatterToModelParallelRegion.apply(input_)


def gather_from_tensor_model_parallel_region(input_):
    return _GatherFromModelParallelRegion.apply(input_)


def scatter_to_sequence_parallel_region(input_):
    return _ScatterToSequenceParallelRegion.apply(input_)


def gather_from_sequence_parallel_region(input_, tensor_parallel_output_grad=True):
    return _GatherFromSequenceParallelRegion.apply(input_, tensor_parallel_output_grad)


def reduce_scatter_to_sequence_parallel_region(input_):
    return _ReduceScatterToSequenceParallelRegion.apply(input_)


# communication for pipeline (from core/pipeline/p2p_comm)
from typing import Optional, List, Union, Callable, Tuple
Shape = Union[List[int], torch.Size]

def _communicate(*, tensor_send_next: Optional[torch.Tensor],
                 tensor_send_prev: Optional[torch.Tensor],
                 recv_prev: bool,
                 recv_next: bool,
                 tensor_shape: Shape,
                 dtype: Optional[torch.dtype]
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    # Create placeholder tensors for receive in forward and backward directions
    # if needed.
    tensor_recv_prev = None
    tensor_recv_next = None

    recv_prev_shape = tensor_shape
    recv_next_shape = tensor_shape

    if recv_prev:
        if dtype is None:
            raise RuntimeError("dtype must be provided if recv_prev is True")
        if tensor_shape is None:
            raise RuntimeError(
                "tensor_shape must be specified if recv_prev is True. "
                "Common tensor_shape is (seq_length, micro_batch_size, hidden_size)"
            )
        requires_grad = True
        if dtype in (torch.bool,):
            requires_grad = False
        tensor_recv_prev = torch.empty(recv_prev_shape,
                                       requires_grad=requires_grad,
                                       device=torch.cuda.current_device(),
                                       dtype=dtype)
    if recv_next:
        if dtype is None:
            raise RuntimeError("dtype must be provided if recv_next is True")
        if tensor_shape is None:
            raise RuntimeError(
                "tensor_shape must be specified if recv_next is True. "
                "Common tensor_shape is (seq_length, micro_batch_size, hidden_size)"
            )
        tensor_recv_next = torch.empty(recv_next_shape,
                                       requires_grad=True,
                                       device=torch.cuda.current_device(),
                                       dtype=dtype)

    # Send tensors in both the forward and backward directions as appropriate.

    r = torch.distributed.get_rank()
    ops = []
    if tensor_send_prev is not None:
        send_prev_op = torch.distributed.P2POp(
            torch.distributed.isend, tensor_send_prev,
            ps.get_pipeline_model_parallel_prev_rank())
        ops.append(send_prev_op)
    if tensor_recv_prev is not None:
        recv_prev_op = torch.distributed.P2POp(
            torch.distributed.irecv, tensor_recv_prev,
            ps.get_pipeline_model_parallel_prev_rank())
        ops.append(recv_prev_op)
    if tensor_send_next is not None:
        send_next_op = torch.distributed.P2POp(
            torch.distributed.isend, tensor_send_next,
            ps.get_pipeline_model_parallel_next_rank())
        ops.append(send_next_op)
    if tensor_recv_next is not None:
        recv_next_op = torch.distributed.P2POp(
            torch.distributed.irecv, tensor_recv_next,
            ps.get_pipeline_model_parallel_next_rank())
        ops.append(recv_next_op)
    if len(ops) > 0:
        reqs = torch.distributed.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
    # To protect against race condition when using batch_isend_irecv().
    # User should assert that we have a modern enough PyTorch to not need this
    torch.cuda.synchronize()

    return tensor_recv_prev, tensor_recv_next


def recv_forward(tensor_shape: Shape,
                 dtype: torch.dtype) -> torch.Tensor:

    assert not ps.is_pipeline_first_stage()

    input_tensor, _ = _communicate(
        tensor_send_next=None,
        tensor_send_prev=None,
        recv_prev=True,
        recv_next=False,
        tensor_shape=tensor_shape,
        dtype=dtype)
    return input_tensor


def recv_backward(tensor_shape: Shape,
                  dtype: torch.dtype) -> torch.Tensor:

    assert not ps.is_pipeline_last_stage()

    _, output_tensor_grad = _communicate(
        tensor_send_next=None,
        tensor_send_prev=None,
        recv_prev=False,
        recv_next=True,
        tensor_shape=tensor_shape,
        dtype=dtype)

    return output_tensor_grad


def send_forward(output_tensor: torch.Tensor) -> None:

    assert not ps.is_pipeline_last_stage()
    assert output_tensor is not None
    _communicate(
        tensor_send_next=output_tensor,
        tensor_send_prev=None,
        recv_prev=False,
        recv_next=False,
        tensor_shape=None,
        dtype=None)


def send_backward(input_tensor_grad: torch.Tensor) -> None:

    assert not ps.is_pipeline_first_stage()
    if input_tensor_grad is None:
        input_tensor_grad = gbuf().get_tensor(None, torch.half, 'send_backward')
    _communicate(
        tensor_send_next=None,
        tensor_send_prev=input_tensor_grad,
        recv_prev=False,
        recv_next=False,
        tensor_shape=None,
        dtype=None)
