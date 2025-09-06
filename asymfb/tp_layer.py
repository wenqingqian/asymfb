import math
import os
import warnings
from typing import Optional

import torch
import torch.nn.functional as F
import torch.nn.init as init
from torch.cuda.amp import custom_bwd, custom_fwd
from torch.nn.parameter import Parameter
from .parallel_state import set_parameter_parallel_mirroring_type, SPMirroringType
from asymfb import get_args

from .communication import (broadcast_to_tensor_model_parallel_region,
                            copy_to_tensor_model_parallel_region,
                            gather_from_sequence_parallel_region,
                            gather_from_tensor_model_parallel_region,
                            mimic_reduce_from_tensor_model_parallel_region,
                            reduce_from_tensor_model_parallel_region,
                            reduce_scatter_to_sequence_parallel_region,
                            scatter_to_tensor_model_parallel_region)
from .cross_entropy import VocabUtility
from .parallel_state import _PARALLEL_STATE as ps
from .utils import divide

_MODEL_PARALLEL_ATTRIBUTE_DEFAULTS = {'tensor_model_parallel': False,
                                      'partition_dim': -1,
                                      'partition_stride': 1}

def copy_tensor_model_parallel_attributes(destination_tensor, source_tensor):
    def maybe_copy(attribute):
        if hasattr(source_tensor, attribute):
            setattr(destination_tensor, attribute,
                    getattr(source_tensor, attribute))
    for attribute in _MODEL_PARALLEL_ATTRIBUTE_DEFAULTS:
        maybe_copy(attribute)

def get_empty_param_tensor(shape_0, shape_1=None, shape_2=None, 
        dtype=torch.float32, device=torch.device("cpu"), tracker_id=None):

    shape = [shape_0, shape_1, shape_2] if shape_2 != None \
            else ([shape_0, shape_1] if shape_1 != None \
            else [shape_0])
    return torch.empty(shape, dtype=dtype, device=device)

def param_is_not_tensor_parallel_duplicate(param):
    return (hasattr(param, 'tensor_model_parallel') and
            param.tensor_model_parallel) or (
                ps.get_tensor_model_parallel_rank() == 0)

class VocabParallelEmbedding(torch.nn.Module):

    def __init__(self, num_embeddings: int, embedding_dim: int, *,
                 params_dtype: torch.dtype=torch.float32):
        super(VocabParallelEmbedding, self).__init__()
        # Keep the input dimensions.
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # Set the detauls for compatibility.
        self.padding_idx = None
        self.max_norm = None
        self.norm_type = 2.
        self.scale_grad_by_freq = False
        self.sparse = False
        self._weight = None

        self.tensor_model_parallel_size = ps.get_split_model_parallel_world_size()
        self.vocab_start_index, self.vocab_end_index = \
            VocabUtility.vocab_range_from_global_vocab_size(
                self.num_embeddings, ps.get_split_model_parallel_rank(),
                self.tensor_model_parallel_size)

        num_embeddings_per_partition = self.vocab_end_index - \
            self.vocab_start_index

        self.weight = Parameter(torch.empty(
            num_embeddings_per_partition, self.embedding_dim,
            device=torch.cuda.current_device(), dtype=params_dtype))
        
        # set_parameter_parallel_mirroring_type(self.weight, SPMirroringType.tensor_parallel)

    def forward(self, input_):

        if self.tensor_model_parallel_size > 1:
            # Build the mask.
            input_mask = (input_ < self.vocab_start_index) | \
                         (input_ >= self.vocab_end_index)
            # Mask the input.
            masked_input = input_.clone() - self.vocab_start_index
            masked_input[input_mask] = 0
        else:
            masked_input = input_
            # Get the embeddings.

        output_parallel = F.embedding(masked_input, self.weight,
                                    self.padding_idx, self.max_norm,
                                    self.norm_type, self.scale_grad_by_freq,
                                    self.sparse)
        # Mask the output embedding.
        if self.tensor_model_parallel_size > 1:
            output_parallel[input_mask, :] = 0.0
        # Reduce across all the model parallel GPUs.
        output = broadcast_to_tensor_model_parallel_region(output_parallel, broadcast_on_forward=False)
        return output

class LinearWithGradAccumulationAndAsyncCommunication(torch.autograd.Function):

    @staticmethod
    @custom_fwd
    def forward(ctx, input, weight, bias):
        
        ctx.save_for_backward(input, weight)
        ctx.use_bias = bias is not None

        total_input = input
        output = torch.matmul(total_input, weight.t())

        if bias is not None:
            output = output + bias
        return output

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_output):
        # r = torch.distributed.get_rank()
        # if r==5:
        #     print(f'[wqq] rank 4 doing linear backward', flush=True)
        input, weight = ctx.saved_tensors
        use_bias = ctx.use_bias

        total_input = input

        grad_input = grad_output.matmul(weight)

        grad_output = grad_output.contiguous()

        grad_output = grad_output.view(grad_output.shape[0] * grad_output.shape[1],
                                       grad_output.shape[2])
        total_input = total_input.view(total_input.shape[0] * total_input.shape[1],
                      total_input.shape[2])

        handle = torch.distributed.all_reduce(
                 grad_input, group=ps.get_tensor_model_parallel_group(), async_op=True)

        grad_weight = grad_output.t().matmul(total_input)

        grad_bias = grad_output.sum(dim=0) if use_bias else None
        
        handle.wait()
        # if r==5:
        #     print(f'[wqq] rank 4 doing linear backward end', flush=True)
        return grad_input, grad_weight, grad_bias

def linear_with_grad_accumulation_and_async_allreduce(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor]
) -> torch.Tensor:
    args = [
        input,
        weight,
        bias
    ]
    return LinearWithGradAccumulationAndAsyncCommunication.apply(*args)


class ColumnParallelLinear(torch.nn.Module):
    def __init__(self, input_size, output_size, *,
                 gather_output=True, stride=1,
                 skip_bias_add=False,
                 params_dtype=torch.float32,
                 init_method=None,
                 tracker_id=None
                 ):
        super(ColumnParallelLinear, self).__init__()

        #TODO

        # Keep input parameters
        self.input_size = input_size
        self.output_size = output_size
        self.gather_output = gather_output
        # Divide the weight matrix along the last dimension.
        world_size = 3

        self.output_size_per_partition = output_size // world_size
        self.skip_bias_add = skip_bias_add

        self.weight = get_empty_param_tensor(
            self.output_size_per_partition, self.input_size, 
            device=torch.cuda.current_device(), dtype=params_dtype, tracker_id=tracker_id)
        if tracker_id is None:
            tracker_id = SPMirroringType.backward
        set_parameter_parallel_mirroring_type(self.weight, tracker_id)
        self.bias = get_empty_param_tensor(
            self.output_size_per_partition,
            device=torch.cuda.current_device(),
            dtype=params_dtype, tracker_id=tracker_id)
        set_parameter_parallel_mirroring_type(self.bias, tracker_id)
        
        # Always initialize bias to zero.
        with torch.no_grad():
            # if tracker_id != None:
            #     set_parameter_parallel_mirroring_type(self.bias, tracker_id)
            # else:
            #     set_parameter_parallel_mirroring_type(self.bias, SPMirroringType.backward)
            self.bias.zero_()


    def forward(self, input_):

        bias = self.bias if not self.skip_bias_add else None

        input_parallel = input_

        # Matrix multiply.
        output_parallel = linear_with_grad_accumulation_and_async_allreduce(
            input=input_parallel,
            weight=self.weight,
            bias=bias
        )
        if self.gather_output:
            # All-gather across the partitions.
            output = gather_from_tensor_model_parallel_region(output_parallel)
        else:
            output = output_parallel
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias


class RowParallelLinear(torch.nn.Module):

    def __init__(self, input_size, output_size, *, 
                 input_is_parallel=False,
                 skip_bias_add=False,
                 params_dtype=torch.float32,
                 init_method=None,
                 ):
        super(RowParallelLinear, self).__init__()

        # Keep input parameters
        self.input_size = input_size
        self.output_size = output_size
        self.input_is_parallel = input_is_parallel
        # Divide the weight matrix along the last dimension.
        world_size = ps.get_tensor_model_parallel_world_size()
        self.input_size_per_partition = divide(input_size, world_size)
        self.skip_bias_add = skip_bias_add

        self.weight = get_empty_param_tensor(
            self.output_size, self.input_size_per_partition,
            device=torch.cuda.current_device(), dtype=params_dtype)
        set_parameter_parallel_mirroring_type(self.weight, SPMirroringType.backward)

        self.bias = Parameter(torch.empty(
            self.output_size, device=torch.cuda.current_device(),
            dtype=params_dtype))

        # Always initialize bias to zero.
        with torch.no_grad():
            self.bias.zero_()

    def forward(self, input_):

        # Set up backprop all-reduce.
        if self.input_is_parallel:
            input_parallel = input_
        else:
            input_parallel = scatter_to_tensor_model_parallel_region(input_)
        # Matrix multiply.
        output_parallel = linear_with_grad_accumulation_and_async_allreduce(
            input=input_parallel,
            weight=self.weight,
            bias=None
        )

        output_ = reduce_from_tensor_model_parallel_region(output_parallel)
        
        if not self.skip_bias_add:
            output = output_ + self.bias if self.bias is not None else output_
            output_bias = None
        else:
            output = output_
            output_bias = self.bias
        return output, output_bias


class RowChunkedLinear(torch.nn.Module):

    def __init__(self, input_size, output_size, *,
                 input_is_parallel=False,
                 skip_bias_add=False,
                 params_dtype=torch.float32,
                 chunk_num=3,
                 init_method=None
                 ):
        super(RowChunkedLinear, self).__init__()
        
        args = get_args()

        # Keep input parameters
        self.input_size = input_size
        self.output_size = output_size
        self.input_is_parallel = input_is_parallel
        self.chunk_num = chunk_num if chunk_num != 0 else 3
        # Divide the weight matrix along the last dimension.
        world_size = self.chunk_num
        self.input_size_per_partition = divide(input_size, world_size)
        self.skip_bias_add = skip_bias_add

        # Initialize weight.
        self.weight = []
        for chunk_id in range(self.chunk_num):
            chunked_weight = get_empty_param_tensor(
                                    self.output_size, self.input_size_per_partition,
                                    device=torch.cuda.current_device(), dtype=params_dtype, tracker_id=chunk_id)
            set_parameter_parallel_mirroring_type(chunked_weight, chunk_id)
            self.weight.append(chunked_weight)
            setattr(self, f'weight_{chunk_id}', chunked_weight)

        self.bias = Parameter(torch.empty(
            self.output_size, device=torch.cuda.current_device(),
            dtype=params_dtype))

        # Always initialize bias to zero.
        with torch.no_grad():
            self.bias.zero_()


    def forward(self, input_):
        """Forward of RowParallelLinear

        Args:
            input_: 3D tensor whose order of dimension is [sequence, batch, hidden]
                NOTE, `input_` here should be a tensor list of size `chunk_num`.

        Returns:
            - output
            - bias
        """
        # Set up backprop all-reduce.
        assert self.input_is_parallel
        assert isinstance(input_, list) and len(input_) == self.chunk_num, \
            "the number of input list must be the same as chunks"

        output_ = None
        for chunk_id in range(self.chunk_num):
            input_parallel = input_[chunk_id]
            # Matrix multiply.
            output_parallel = linear_with_grad_accumulation_and_async_allreduce(
                input=input_parallel,
                weight=self.weight[chunk_id],
                bias=None
            )
            # Sum-up across all the partitions.
            if output_ == None:
                output_ = output_parallel
            else:
                output_ += output_parallel

        output_ = mimic_reduce_from_tensor_model_parallel_region(output_)

        if not self.skip_bias_add:
            output = output_ + self.bias if self.bias is not None else output_
            output_bias = None
        else:
            output = output_
            output_bias = self.bias
        return output, output_bias
