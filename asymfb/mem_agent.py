import torch
from asymfb import get_args
class GlobalMemoryBuffer:
    def __init__(self):

        self.buffer = {}
        args = get_args()
        self.main_shape = (args.seq_length, args.micro_batch_size, args.hidden_size)
        self.index = 0
        self._fill_buffer()

    def get_tensor(self, shape, dtype, name):
        if shape is None:
            shape = self.main_shape
        if (name, dtype) in self.buffer.keys():
            return self.buffer[(name, dtype)]
        self.buffer[(name, dtype)] = \
            torch.empty(shape, dtype=dtype, device=torch.cuda.current_device(), requires_grad=False)
        return self.buffer[(name, dtype)]

    def get_zero_tensor_like(self, tensor):
        return torch.zeros_like(tensor)
    
    def get_zero_tensor(self, shape):
        return torch.zeros(shape, dtype=torch.half, device=torch.cuda.current_device())
    
    def set_tensor(self, tensor_id, tensor_value):
        pass

    def add_tensor_buffer_like(self, tensor_id, tensor_value):
        pass

    def get_tensor_remote(self, tensor_id):
        self.index += 1
        self.index %= 100
        return self.buffer[('main',torch.half)][self.index]
    
    def _fill_buffer(self):
        self.buffer[('main', torch.half)] = \
            [torch.empty(self.main_shape, dtype=torch.half, device=torch.cuda.current_device(), requires_grad=False) for _ in range(100)]