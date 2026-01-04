# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

"""Utility functions used throughout Megatron core"""
from functools import reduce
import operator

import torch

from megatron.core import logging, DEBUG


def ensure_divisibility(numerator, denominator):
    """Ensure that numerator is divisible by the denominator."""
    assert numerator % denominator == 0, "{} is not divisible by {}".format(
        numerator, denominator
    )


def divide(numerator, denominator):
    """Ensure that numerator is divisible by the denominator and return
    the division value."""
    ensure_divisibility(numerator, denominator)
    return numerator // denominator

def get_attr_wrapped_model(model, attr):
    """Get an attribute from a wrapped model"""
    if isinstance(model, list):
        raise RuntimeError("_get_attr_wrapped_model given a list of models")

    universal_decorators = []
    while not hasattr(model, attr):
        if not hasattr(model, "module"):
            raise RuntimeError(f"_get_attr_wrapped_model couldn't find attribute {attr}")

        if hasattr(model, "universal_decorator"):
            universal_decorators.append(getattr(model, "universal_decorator"))
        model = model.module
    
    unwrapped_attr = getattr(model, attr)
    if len(universal_decorators) == 0 or \
      not hasattr(unwrapped_attr, "__call__") or \
      isinstance(unwrapped_attr, torch.nn.Module):
        #@audit-print print("getting non-decorated attr ", attr, ", reason is {} {} {}.".format(len(universal_decorators), hasattr(unwrapped_attr, "__call__"), hasattr(unwrapped_attr, "forward")))
        return unwrapped_attr
    else:
        for decorator in universal_decorators[::-1]:
            unwrapped_attr = decorator(unwrapped_attr)
        return unwrapped_attr

def get_model_type(model):
    return get_attr_wrapped_model(model, 'model_type')


class GlobalMemoryBuffer:
    """Global buffer to avoid dynamic memory allocations.
    Caller should ensure that buffers of the same name
    are not used concurrently."""

    def __init__(self):
        self.buffer = {}
        self.bucket = {}
        self.activation_bucket_len = {}
        self.weight_bucket_len = {}
        self.tamed = {}

        # *DEBUG check memory occupancy 
        self.debug_flag = logging.do_log_flag()
        self.debug_flag = True
        self.mem_occupancy_list  = []
        self.mem_buffer_acc_size = 0
        self.mem_buffer_acc_size_l = [0,0]

    def get_tensor(self, tensor_shape, dtype, name, required_len_min=0, start=0, device=None, as_param=False):
        required_len_actual = reduce(operator.mul, tensor_shape, 1)
        required_len = max(required_len_min, required_len_actual)
        if self.buffer.get((name, dtype), None) is None or \
                self.buffer[(name, dtype)].numel() < required_len:
            assert start == 0

            if self.debug_flag:
                s = required_len * dtype.itemsize
                self.mem_occupancy_list.append((s,f"{name}/param?{as_param}/{tensor_shape}"))
                self.mem_buffer_acc_size += s
                if as_param:
                    self.mem_buffer_acc_size_l[0] += s
                else:
                    self.mem_buffer_acc_size_l[1] += s

            named_buffer = \
                torch.empty(required_len,
                            dtype=dtype,
                            device=torch.cuda.current_device() if device==None else device,
                            requires_grad=False)
            self.buffer[(name, dtype)] = named_buffer

        named_buffer_piece = self.buffer[(name, dtype)][start:start+required_len_actual].view(*tensor_shape)
        if as_param:
            return torch.nn.parameter.Parameter(named_buffer_piece)
        else:
            return named_buffer_piece

    def get_tensor_in_bucket(self, tensor_shape, dtype, name, bucket_name, device=None, mode="activation"):
        if mode == "activation":
            bucket_len = self.activation_bucket_len
            as_param = False
        elif mode == "weight":
            bucket_len = self.weight_bucket_len
            as_param = True
        else:
            assert 0, "Unknown mode {}".format(mode)
            
        # initialize the bucket
        if bucket_name not in self.bucket:
            self.bucket[bucket_name] = {}
        if dtype not in self.bucket[bucket_name]:
            # first element stand for offset, second stand for the list of (name, dtype)
            self.bucket[bucket_name][dtype] = [0, []]
            if dtype in bucket_len:
                self.get_tensor(bucket_len[dtype], dtype, bucket_name, device=device, as_param=as_param)

        # get tensor
        if dtype not in bucket_len:
            # if tame_bucketed_tensor not called, temporarily fall back to old method.
            # the name of tensors conflicts with that of buckets, avoid it with additional label!
            tensor = self.get_tensor(tensor_shape, dtype, ("raw_tensor", name), device=device, as_param=as_param)
            self.tamed[bucket_name] = False
        else:
            offset = self.bucket[bucket_name][dtype][0]
            # please note, use bucket_name here instead of tensor name. this is to ensure tensor uses the bucket buffer.
            tensor = self.get_tensor(tensor_shape, dtype, bucket_name, start=offset, device=device, as_param=as_param)
            
        self.bucket[bucket_name][dtype][0] += reduce(operator.mul, tensor_shape, 1)
        self.bucket[bucket_name][dtype][1].append(tensor)
        return tensor

    def tame_bucketed_tensor(self, bucket_name, mode="activation"):
        if mode == "activation":
            bucket_len = self.activation_bucket_len
        elif mode == "weight":
            bucket_len = self.weight_bucket_len
        else:
            assert 0, "Unknown mode {}".format(mode)

        for dtype in self.bucket[bucket_name]:
            bucket_len_dtype = self.bucket[bucket_name][dtype][0]
            example_tensor = self.bucket[bucket_name][dtype][1][0]
            device = example_tensor.device
            bucket_len[dtype] = torch.Size([bucket_len_dtype])
            self.get_tensor(torch.Size([bucket_len_dtype]), dtype, bucket_name, device=device)
            offset = 0
            for tensor in self.bucket[bucket_name][dtype][1]:
                tensor_as_piece = self.get_tensor(tensor.shape, dtype, bucket_name, start=offset, device=device)

                piece_len = reduce(operator.mul, tensor.shape, 1)
                offset += piece_len
                tensor_as_piece.copy_(tensor)
                #@audit-print
                if DEBUG.get_marked() != None and tensor.data_ptr() == DEBUG.get_marked().data_ptr():
                    DEBUG.set_test_param(tensor_as_piece)
                    logging.do_log(None, "set tensor_as_piece to test tensor, range {} to {} in bucket {}".format(offset-piece_len, offset, bucket_name))
                elif DEBUG.get_marked() == None:
                    logging.do_log(None, "set tensor_as_piece failed, because marked tensor not set.")

                tensor.data = tensor_as_piece.data
                DEBUG.touch_param("instant check after setting data")

            #@audit-print
            logging.store_mid_tensor("after_tamed_{}_{}".format(str(bucket_name), dtype), self.buffer[(bucket_name, dtype)], data_category="agent")
            if DEBUG.get_marked() != None:
                DEBUG.touch_param("later check at end of tame")
            else:
                logging.do_log(None, "touch tensor_as_piece failed, because marked tensor not set. However, bucket {}/{} not empty, contains {} elements.".format(bucket_name, dtype, len(self.bucket[bucket_name][dtype][1])))

        self.tamed[bucket_name] = True

    def get_full_tensor_in_bucket(self, bucket_name):
        # assert bucket_name not in self.tamed or self.tamed[bucket_name], "{} in {}".format(bucket_name, self.tamed)
        ret = {}
        for dtype in self.bucket[bucket_name]:
            full_tensor_len = self.bucket[bucket_name][dtype][0]
            # if (bucket_name, dtype) not in self.buffer:
            #     self.create_for_backward(bucket_name,dtype)
            assert (bucket_name, dtype) in self.buffer, "how can this {} not be in? check all: {}".format(bucket_name, self.buffer.keys())
            ret_tensor = self.buffer[(bucket_name, dtype)]
            ret[dtype] = ret_tensor
        return ret

    def record(self, shape, name, as_param, dtype=torch.float16):
        if not self.debug_flag:
            return
        
        if not isinstance(shape, list) and not isinstance(shape, tuple):
            shape = (shape,)
        numel = 1
        for dim in shape:
            numel *= dim

        bytes_per_element = dtype.itemsize
        size_in_bytes = numel * bytes_per_element

        desc = f"{name}/param?{as_param}/{shape}"
        self.mem_occupancy_list.append((size_in_bytes, desc))

        self.mem_buffer_acc_size += size_in_bytes
        if as_param:
            self.mem_buffer_acc_size_l[0] += size_in_bytes
        else:
            self.mem_buffer_acc_size_l[1] += size_in_bytes

    def debug_print(self):
        if not self.debug_flag:
            return
        from megatron.core import parallel_state

        import sys
        color_support = sys.stdout.isatty()
        c1 = '\033[1;34m' if color_support else ''
        c2 = '\033[0m' if color_support else ''
        c3 = '\033[1;36m' if color_support else ''
        c4 = '\033[1;33m' if color_support else ''
        c5 = '\033[1;32m' if color_support else ''

        lines = [f"\n{c1}========== memory buffer occupancy with rank {parallel_state.get_split_model_parallel_rank()} =========={c2}"]

        idx_strs = [str(idx) for idx, _ in enumerate(self.mem_occupancy_list)]
        val_strs = [f"{(item[0] // 1024) // 1024}" for idx, item in enumerate(self.mem_occupancy_list)]

        mem_acc_str = str(self.mem_buffer_acc_size // 1024 // 1024)
        max_idx_len = max(max(len(s) for s in idx_strs), 5)
        max_val_len = max(max(len(s) for s in val_strs), len(mem_acc_str))
        mem_acc_str = mem_acc_str.rjust(max_val_len)

        for idx, item in enumerate(self.mem_occupancy_list):
            idx_str = str(idx).rjust(max_idx_len)
            val = (item[0] // 1024) // 1024
            val_str = f"{val}".rjust(max_val_len)
            
            line = f"{c3}    {idx_str}{c2} | {c4}{val_str}MB{c2} | {c5}{item[1]}{c2}"
            lines.append(line)
        
        lines.append(f"{c3}Summation{c2} : {c4}{mem_acc_str}MB{c2} "
                     f"+ {3*self.mem_buffer_acc_size_l[0]//1024//1024}MB = "
                     f"{self.mem_buffer_acc_size // 1024 // 1024+3*self.mem_buffer_acc_size_l[0]//1024//1024}MB| "
                     f"Param {self.mem_buffer_acc_size_l[0]//1024//1024}MB and "
                     f"Non-Param {self.mem_buffer_acc_size_l[1]//1024//1024}MB "
                     f"optimizer+grad maybe {3*self.mem_buffer_acc_size_l[0]//1024//1024}MB")
        
        lines.append(f"{c3} MaxAlloc{c2} : {c4}{torch.cuda.max_memory_allocated()//1024**2:.0f}MB{c2}")

        lines.append("========== ====== ====== ========= ==== ==== = ==========")
        print("\n".join(lines))


def _kernel_make_viewless_tensor(inp, requires_grad):
    '''Make a viewless tensor.

    View tensors have the undesirable side-affect of retaining a reference
    to the originally-viewed tensor, even after manually setting the '.data'
    field. This method creates a new tensor that links to the old tensor's
    data, without linking the viewed tensor, referenced via the '._base'
    field.
    '''
    out = torch.empty(
        (1,),
        dtype = inp.dtype,
        device = inp.device,
        requires_grad = requires_grad,
    )
    out.data = inp.data
    return out

class MakeViewlessTensor(torch.autograd.Function):
    '''
    Autograd function to make a viewless tensor.

    This function should be used in cases where the computation graph needs
    to be propagated, but we only want a viewless tensor (e.g.,
    ParallelTransformer's hidden_states). Call this function by passing
    'keep_graph = True' to 'make_viewless_tensor()'.
    '''
    @staticmethod
    def forward(ctx, inp, requires_grad):
        return _kernel_make_viewless_tensor(inp, requires_grad)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None

def make_viewless_tensor(inp, requires_grad, keep_graph):
    '''
    Entry-point for creating viewless tensors.

    This method should be used, rather than calling 'MakeViewlessTensor'
    or '_kernel_make_viewless_tensor' directly. This method acts as a
    switch for determining if an autograd function or a regular method
    should be used to create the tensor.
    '''

    # return tensor as-is, if not a 'view'
    if inp._base is None:
        return inp

    # create viewless tensor
    if keep_graph:
        return MakeViewlessTensor.apply(inp, requires_grad)
    else:
        return _kernel_make_viewless_tensor(inp, requires_grad)

def assert_viewless_tensor(tensor, extra_msg = None):
    '''Assert that a tensor is not a view (i.e., its '._base' field is
    not set).'''
    if isinstance(tensor, list):
        [ assert_viewless_tensor(t) for t in tensor ]
        return tensor
    if not isinstance(tensor, torch.Tensor):
        return tensor
    assert tensor._base is None, (
        "Ensure tensor._base is None before setting tensor.data or storing "
        "tensor to memory buffer. Otherwise, a memory leak will occur (and "
        "likely accumulate over iterations). %s"
    ) % extra_msg
    return tensor

def safely_set_viewless_tensor_data(tensor, new_data_tensor):
    '''Safely set tensor's '.data' field.

    Check first that the tensor is viewless (i.e., '._base' not set). If not,
    raise an exception.
    '''
    assert_viewless_tensor(tensor, extra_msg = "FYI, tensor._base has shape %s, and new_data_tensor has shape %s." % ("--" if tensor._base is None else tensor._base.shape, new_data_tensor.shape))
    tensor.data = new_data_tensor
