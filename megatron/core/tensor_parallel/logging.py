import os
import torch
from megatron import get_args
from megatron.core.logging import get_store_mid_tensor_cnt, set_store_mid_tensor_cnt

def init_log(rank):
  args = get_args()
  if args.no_log:
    return
  if rank == 0:
    dir_name_0 = "/workspace/data/log/log"
    dir_name_1 = "/workspace/data/log/stat"
    if not os.path.exists(dir_name_0):
      os.mkdir(dir_name_0)
    if not os.path.exists(dir_name_1):
      os.mkdir(dir_name_1)
  torch.distributed.barrier()

def do_log_flag():
  args = get_args()
  if args.no_log:
    return False
  return True

def do_log_with_rank(info="", flush=False):
  args = get_args()
  if args.no_log:
    return
  from megatron.core import mpu
  do_log_raw(f"----> rank {mpu.get_split_model_parallel_rank()} : {info}\n", flush=flush)

def do_log(rank, tag=None, info="", category="log",flush=False):
  args = get_args()
  if args.no_log:
    return
  if tag == None and isinstance(rank, str):
    do_log_raw(rank,flush)
    return
  if rank == None:
    rank = torch.distributed.get_rank()
  dir_name = "/workspace/data/log/" + category
  file_name = dir_name + "/log_"+str(rank)+".txt"
  if os.path.exists(file_name):
    with open(file_name, "a") as log_file:
      log_file.write(tag+" "+str(info)+"\n")
  else:
    with open(file_name, "w") as log_file:
      log_file.write(tag+" "+str(info)+"!\n")

def do_log_raw(log,flush):
  print(log,flush)

def check_mem_occupied(tag=""):
  from megatron.core import mpu
  if mpu.get_split_model_parallel_world_size() > 1:
    rank = mpu.get_split_model_parallel_rank()
  else:
    rank = mpu.get_tensor_model_parallel_rank()
  do_log(rank, "occupied memory: {}\t {}".format(torch.cuda.max_memory_allocated()/1024**2, tag), category="stat")


def store_mid_tensor(tensor_, name_, data_category, cnt_by_name=True, rank=True):
  args = get_args()
  if args.no_store_mid_tensor:
    return
  if isinstance(tensor_, str) or isinstance(name_, torch.Tensor):
    tensor, name, type_ = name_, tensor_, data_category
  else:
    tensor, name, type_ = tensor_, name_, data_category

  assert (
    isinstance(tensor, torch.Tensor) or
    (isinstance(tensor, dict) and all(isinstance(x, torch.Tensor) for x in tensor.values()))
  ), f"tensor type: {type(tensor)}, name type: {type(name)}"

  pt_path = args.store_mid_tensor_path
  if args.store_mid_tensor_in_categories:
    pt_path += f"/{type_}/"
  store_mid_tensor_cnt = get_store_mid_tensor_cnt()
  postfix = ""
  if cnt_by_name:
    if name not in store_mid_tensor_cnt:
      store_mid_tensor_cnt[name] = 0
      set_store_mid_tensor_cnt(store_mid_tensor_cnt)
    postfix = f"cnt{store_mid_tensor_cnt[name]}."
  if rank:
    ranki = torch.distributed.get_rank()
    postfix = f"{postfix}rank{ranki}."
  if type_ in args.store_mid_tensor_type:
    if cnt_by_name:
      store_mid_tensor_cnt[name] += 1
    check_pt_path_and_build(pt_path)
    torch.save(tensor, f"{pt_path}/{name}.{postfix}pt")
  set_store_mid_tensor_cnt(store_mid_tensor_cnt)

def check_pt_path_and_build(pt_path):
  os.system(f"mkdir -p {pt_path}")