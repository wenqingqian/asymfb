import torch

def _do_log(msg):
    return
    with open(f'{torch.distributed.get_rank()}_log.log', 'a') as file:
        print(msg, file=file, flush=True)