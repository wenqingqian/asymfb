import os
import torch
from functools import partial
from megatron import get_args

_STORE_MID_TENSOR = 0
_LOCKED = False

def init_log(rank):
  args = get_args()
  if args.no_store_mid_tensor:
    # only for wqq
    return
  if rank == 0:
    dir_name_0 = "/work/home/xdb4_guanli1/wenqingqian/ifspark_from_nv/data/log/log"
    dir_name_1 = "/work/home/xdb4_guanli1/wenqingqian/ifspark_from_nv/data/log/stat"
    if not os.path.exists(dir_name_0):
      os.mkdir(dir_name_0)
    if not os.path.exists(dir_name_1):
      os.mkdir(dir_name_1)
  torch.distributed.barrier()

def do_log(rank, tag, info="", category="log"):
  args = get_args()
  if args.no_store_mid_tensor:
    # only for wqq
    return
  if rank == None:
    rank = torch.distributed.get_rank()
    
  dir_name = "/work/home/xdb4_guanli1/wenqingqian/ifspark_from_nv/data/log/" + category
  file_name = dir_name + "/log_"+str(rank)+".txt"
  if os.path.exists(file_name):
    with open(file_name, "a") as log_file:
      log_file.write(tag+" "+str(info)+"\n")
  else:
    with open(file_name, "w") as log_file:
      log_file.write(tag+" "+str(info)+"!\n")

def store_mid_tensor(tag, tensor, rank=None, data_category="mid_tensor", store_level=2):
  return
  args = get_args()
  if args.no_store_mid_tensor:
    # only for wqq
    return

  if rank == None:
    rank = torch.distributed.get_rank()

  global _STORE_MID_TENSOR, _LOCKED
  do_log(rank, " locked {}, store_mid_tensor {}".format(_LOCKED, _STORE_MID_TENSOR), )
  do_log(rank, " storing " + data_category + " " + tag[-15:], )

  # if _STORE_MID_TENSOR < store_level:
  #   return

  dir_name = "/work/home/xdb4_guanli1/wenqingqian/ifspark_from_nv/data/log/log_"+str(rank)
  if not os.path.exists(dir_name):
    os.mkdir(dir_name)
  if not os.path.exists(os.path.join(dir_name, data_category)):
    os.mkdir(os.path.join(dir_name, data_category))

  replicate_file_name_count = 0
  file_name = tag + str(replicate_file_name_count) + ".pt"
  while os.path.exists(os.path.join(dir_name, data_category, file_name)):
    replicate_file_name_count += 1
    file_name = tag + str(replicate_file_name_count) + ".pt"

  do_log(rank, " storing " + str(replicate_file_name_count) + " succeeded!", )

  path = os.path.join(dir_name, data_category, file_name)
  torch.save(tensor, path)
  # print("[rank ", rank, "]: saving to path ", path)
  return path

def check_mem_occupied(tag=""):
  from megatron.core import mpu
  if mpu.get_split_model_parallel_world_size() > 1:
    rank = mpu.get_split_model_parallel_rank()
  else:
    rank = mpu.get_tensor_model_parallel_rank()
  do_log(rank, "occupied memory: {}\t {}".format(torch.cuda.max_memory_allocated()/1024**2, tag), category="stat")

def set_allow_store_mid_tensor(val):
  if val == True:
    val = 2
  elif val == False:
    val = 0
  global _LOCKED
  if not _LOCKED:
    global _STORE_MID_TENSOR
    _STORE_MID_TENSOR = val

def lock_allow_store(lock=True, val=3):
  global _LOCKED
  _LOCKED = lock
  global _STORE_MID_TENSOR
  _STORE_MID_TENSOR = val

def store_grad_hook(tensor, tag, store_level=3):

  def backward_hook(grad, t):
    set_allow_store_mid_tensor(False)
    store_mid_tensor(t, grad)
    set_allow_store_mid_tensor(False)

  if _STORE_MID_TENSOR >= store_level:
    tensor.register_hook(partial(backward_hook, t=tag))
