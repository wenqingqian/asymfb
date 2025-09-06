import torch
from asymfb import get_global_mem_buffer as gbuf
from .global_vars import set_doing_recomputation
from torch.utils.checkpoint import detach_variable


class CheckpointFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, run_function, *args):
        ctx.run_function = run_function

        with torch.no_grad():
            outputs = run_function(*args)

        ctx.arg_list_without_tensor = list(map(lambda x: None if isinstance(x, torch.Tensor) else x, args))
        ctx.num_dict = {}
        ctx.num_dict["args"] = []
        ctx.req_grad = []
        def tensor_need_deallocate(arg):
            is_tensor = isinstance(arg, torch.Tensor)
            if is_tensor:
                if arg.dtype == torch.float16 or \
                       arg.dtype == torch.float32 or \
                       arg.dtype == torch.float64:
                    if arg.requires_grad == True:
                        return False
                    return True
            return False

        ctx.arg_list_without_tensor = list(map(lambda x: None if tensor_need_deallocate(x) else x, args))

        for arg_index, arg in enumerate(args):
            if tensor_need_deallocate(arg):
                arg_name = gbuf().add_tensor_buffer_like(str(arg_index), arg)
                ctx.num_dict["args"].append(arg_name)
                ctx.req_grad.append(arg.requires_grad)

                gbuf().set_tensor(arg_name, arg)
            else:
                ctx.num_dict["args"].append(None)
                ctx.req_grad.append(False)

        return outputs

    @staticmethod
    def backward(ctx, *args):
        if not torch.autograd._is_checkpoint_valid():
            raise RuntimeError("Checkpointing is not compatible with .grad(), "
                               "please use .backward() if possible")

        arg_name_list = ctx.num_dict["args"]
        inputs = ctx.arg_list_without_tensor.copy()
        for arg_index, arg_name in enumerate(arg_name_list):
            if arg_name == None:
                # this arg is not a tensor. inputs get it from ctx.arg_list_without_tensor.
                continue
            # this arg is a tensor. inputs get it from somewhere else, namely activation_agent.
            arg_name = arg_name_list[arg_index]
            arg = gbuf().get_tensor_remote(arg_name)
            inputs[arg_index] = arg
        inputs = tuple(inputs)

        # Compute the forward pass.
        for (inp, req_grad) in zip(inputs, ctx.req_grad):
            if req_grad:
                inp.requires_grad = True
        detached_inputs = detach_variable(inputs)
        with torch.enable_grad():
            set_doing_recomputation(True)
            outputs = ctx.run_function(*detached_inputs)
            set_doing_recomputation(False)

        # Set the states back to what it was at the start of this function.


        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)

        torch.autograd.backward(outputs, args, retain_graph=False)
        grads = tuple(inp.grad if isinstance(inp, torch.Tensor) else inp
                      for inp in detached_inputs)

        return (None,) + grads

def checkpoint(function, *args):
    return CheckpointFunction.apply(function, *args)