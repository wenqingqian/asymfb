from functools import reduce
import operator
from typing import Optional, List, Union, Callable, Tuple

import torch

from megatron import core, get_args
from megatron.core.parallel_state import (
    get_split_model_parallel_group,
    get_split_model_parallel_group_cpu,
    get_split_model_parallel_rank,
    get_split_model_parallel_world_size,
    get_split_model_parallel_forward_ranks,
    get_global_memory_buffer,
    initialize_model_parallel,
    destroy_model_parallel,
    set_split_model_parallel_warmup,
)

import time

import torch.multiprocessing as mp
from datetime import timedelta

from megatron.core.tensor_parallel.logging import do_log

_COMM_METHOD = "broadcast"
_BATCH_SEND_RECV = False

def set_subproc_comm_method(method):
  assert method == "broadcast" or method == "isend/recv", "method not supported for subprocess: {}".format(method)
  global _COMM_METHOD
  _COMM_METHOD = method

#* function for the subprocess
def subprocess_schedule_buffer_transfer(some_zero, args, p2c_pipe, p_c_queue, c_p_queue, current_device, init_only):
  parallel_rank = 500
  try:
    torch.cuda.set_device(current_device)
    # initialize nccl group, together with the main processes. this is because only one nccl group at a time is allowed.
    activation_comm_group = None
    torch.distributed.init_process_group(
      backend=args.distributed_backend,
      world_size=2*args.world_size, rank=args.rank + args.world_size,
      timeout=timedelta(minutes=args.distributed_timeout_minutes))
    initialize_model_parallel(args.tensor_model_parallel_size,
                                args.pipeline_model_parallel_size,
                                args.split_model_parallel_size,
                                args.virtual_pipeline_model_parallel_size,
                                args.pipeline_model_parallel_split_rank, is_parent_process=False)
    activation_comm_group = get_split_model_parallel_group()
    activation_comm_group_cpu = get_split_model_parallel_group_cpu()
    activation_comm_group_world_size = torch.distributed.get_world_size(group=activation_comm_group)
    global _COMM_METHOD
    if args.world_size > 2:
      assert _COMM_METHOD == "broadcast", "for more than two cards, isend/recv is not allowed."

    torch.distributed.barrier(group=activation_comm_group)

    parallel_rank = torch.distributed.get_rank()
    do_log(parallel_rank, "finished activation_agent group initialization")
    split_parallel_rank = torch.distributed.get_rank(activation_comm_group)

    if not init_only:
      # id2obj_dict is treated differently for forward and backward.
      # forward initializes and sends alternately. backward initializes first, and recvs later.
      if split_parallel_rank == 0:
        id2obj_dict = {}
        sender_loop(parallel_rank, id2obj_dict, activation_comm_group, activation_comm_group_cpu, p_c_queue, c_p_queue, p2c_pipe, current_device)
      else:
        id2obj_dict = p2c_pipe.recv()
        recver_loop(parallel_rank, id2obj_dict, activation_comm_group, activation_comm_group_cpu, p_c_queue, c_p_queue, p2c_pipe, current_device)
    destroy_model_parallel()
  except Exception as e:
    import traceback
    do_log(parallel_rank, "something went wrong: ", traceback.format_exc())
  return


def sender_loop(parallel_rank, id2obj_dict, activation_comm_group, activation_comm_group_cpu, p_c_queue, c_p_queue, p2c_pipe, current_device):
  global _COMM_METHOD
  global _BATCH_SEND_RECV
  batch_send_recv = _BATCH_SEND_RECV and _COMM_METHOD == "isend/recv"
  while True:
    buffer_id, queue_size = get_from_parent_process(p_c_queue, p2c_pipe, id2obj_dict, parallel_rank)
    do_log(parallel_rank, "the first to be send is", buffer_id)
    # tell its partner how many members are to be sent.
    queue_size_tensor = torch.tensor([queue_size], dtype=torch.int32, device=torch.cuda.current_device())
    size_req = sender_comm_async_op(queue_size_tensor, activation_comm_group)
    size_req.wait()
    do_log(parallel_rank, "seems the current number of elements to send is", queue_size+1)
    buffer_id_list = [buffer_id]
    device_list = []

    send_tensor_slot_index = id2obj_dict[buffer_id]["occupied_range"][0]
    #? when get_empty_tensor is allowed later, the assertion need to be changed into some wait on p_c_queue
    assert id2obj_dict[buffer_id]["valid_to_schedule"][send_tensor_slot_index] == True, \
      "Seems this slot is not valid to schedule yet, that is buffer_id "+str(buffer_id)+" and slot index "+str(send_tensor_slot_index)
    send_tensor = id2obj_dict[buffer_id]["buffer"][send_tensor_slot_index]
    send_ops = []
    send_ops_cpu = []
    if send_tensor.device == torch.device("cpu"):
      send_ops_cpu.append(sender_comm_async_op(send_tensor, activation_comm_group_cpu, batch=batch_send_recv))
      device_list.append("cpu")
    else:
      send_ops.append(sender_comm_async_op(send_tensor, activation_comm_group, batch=batch_send_recv))
      device_list.append("cuda")
    for i in range(queue_size):
      buffer_id, _ = get_from_parent_process(p_c_queue, p2c_pipe, id2obj_dict, parallel_rank)

      buffer_id_list.append(buffer_id)
      # find all available tensors in buffer_id, send them.
      send_tensor_slot_index = id2obj_dict[buffer_id]["occupied_range"][0]
      #? when get_empty_tensor is allowed later, the assertion need to be changed into some wait on p_c_queue
      assert id2obj_dict[buffer_id]["valid_to_schedule"][send_tensor_slot_index] == True, \
        "Seems this slot is not valid to schedule yet, that is buffer_id "+str(buffer_id)+" and slot index "+str(send_tensor_slot_index)
      send_tensor = id2obj_dict[buffer_id]["buffer"][send_tensor_slot_index]
      if send_tensor.device == torch.device("cpu"):
        send_ops_cpu.append(sender_comm_async_op(send_tensor, activation_comm_group_cpu, batch=batch_send_recv))
        device_list.append("cpu")
      else:
        send_ops.append(sender_comm_async_op(send_tensor, activation_comm_group, batch=batch_send_recv))
        device_list.append("cuda")

    do_log(parallel_rank, "trying to send", buffer_id_list)

    if batch_send_recv == "isend/recv":
      reqs_cpu = torch.distributed.batch_isend_irecv(send_ops_cpu)
      reqs = torch.distributed.batch_isend_irecv(send_ops)
    else:
      # not the best way to do this. the meaning of send_ops is different for batch_send_recv True and False
      reqs_cpu = send_ops_cpu
      reqs = send_ops

    req_num = 0
    req_num_cpu = 0
    for buffer_id, device_type in zip(buffer_id_list, device_list):
      if device_type == "cpu":
        reqs_cpu[req_num_cpu].wait()
        req_num_cpu += 1
      else:
        reqs[req_num].wait()
        req_num += 1
      copy_count = id2obj_dict[buffer_id]["timer"].shape[0]
      id2obj_dict[buffer_id]["occupied_range"][0] = (id2obj_dict[buffer_id]["occupied_range"][0]+1)%copy_count
      # if sending the last element, use -1 to represent it is empty.
      if id2obj_dict[buffer_id]["occupied_range"][0] == id2obj_dict[buffer_id]["occupied_range"][1]:
        id2obj_dict[buffer_id]["occupied_range"][:] = -1
      c_p_queue.put(buffer_id)    

      do_log(parallel_rank, "successfully send", buffer_id)


def recver_loop(parallel_rank, id2obj_dict, activation_comm_group, activation_comm_group_cpu, p_c_queue, c_p_queue, p2c_pipe, current_device):
  global _COMM_METHOD
  global _BATCH_SEND_RECV
  batch_send_recv = _BATCH_SEND_RECV and _COMM_METHOD == "isend/recv"
  next_recv = 0
  while True:
    # tell its partner how many members are to be sent.
    queue_size_tensor = torch.tensor([0], dtype=torch.int32, device=torch.cuda.current_device())
    size_req = recver_comm_async_op(queue_size_tensor, activation_comm_group)
    size_req.wait()
    queue_size = queue_size_tensor[0].item() + 1
    do_log(parallel_rank, "seems the current number of element to recv is ", queue_size)
    # find all tensors in buffer_id, recv them in order.
    recv_ops = []
    recv_ops_cpu = []
    buffer_id_list = []
    device_list = []
    # get a number of queue_size buffer_id's
    while len(recv_ops) + len(recv_ops_cpu) < queue_size:
      buffer_id = next_recv
      do_log(parallel_rank, "checking buffer id ", buffer_id)
      if "buffer" in id2obj_dict[buffer_id]:
        do_log(parallel_rank, "    going to constructing recv op for id", buffer_id)
        buffer_id_list.append(buffer_id)
        next_recv = (buffer_id+1) % len(id2obj_dict)
        if not "buffer" in id2obj_dict[next_recv]:
          next_recv = (buffer_id+2) % len(id2obj_dict)
          assert "buffer" in id2obj_dict[next_recv], \
            "two neighboring slot are indexing slots. this should not be allowed. the two slot id are {} and {}" \
              .format((buffer_id+1)%len(id2obj_dict), next_recv)
        copy_count = id2obj_dict[buffer_id]["timer"].shape[0]
        # wait for the parent process to clarify that this buffer still has empty slot
        while True:
          occupied_range = id2obj_dict[buffer_id]["occupied_range"]
          if (occupied_range[0] - occupied_range[1])%copy_count == 0 and occupied_range[0] != -1:
            # the buffer is full, don't recv yet
            do_log(parallel_rank, "    full buffer: ", buffer_id)
            get_from_parent_process(p_c_queue, p2c_pipe, id2obj_dict, parallel_rank)
          else:
            if occupied_range[0] == -1:
              occupied_range[:] = 0
            break
        empty_buffer_slot_index = id2obj_dict[buffer_id]["occupied_range"][1]
        buffer_tensor = id2obj_dict[buffer_id]["buffer"][empty_buffer_slot_index]
        if buffer_tensor.device == torch.device("cpu"):
          do_log(parallel_rank, "    constructing recv op cpu for id", buffer_id)
          device_list.append("cpu")
          recv_ops_cpu.append(recver_comm_async_op(buffer_tensor, activation_comm_group_cpu, batch=batch_send_recv))
        else:
          do_log(parallel_rank, "    constructing recv op for id", buffer_id)
          device_list.append("cuda")
          recv_ops.append(recver_comm_async_op(buffer_tensor, activation_comm_group, batch=batch_send_recv))
      
    
    do_log(parallel_rank, "trying to recv", buffer_id_list)
    if _COMM_METHOD == "isend/recv":
      reqs_cpu = torch.distributed.batch_isend_irecv(recv_ops_cpu)
      do_log(parallel_rank, "    waiting on cpu ...")
      reqs = torch.distributed.batch_isend_irecv(recv_ops)
      do_log(parallel_rank, "    waiting on cuda")
    else:
      reqs_cpu = recv_ops_cpu
      reqs = recv_ops

    req_num = 0
    req_num_cpu = 0
    for (buffer_id, device_type) in zip(buffer_id_list, device_list):
      if device_type == "cpu":
        do_log(parallel_rank, "trying to recv on cpu ", buffer_id)
        reqs_cpu[req_num_cpu].wait()
        req_num_cpu += 1
        do_log(parallel_rank, "    successfully recved on cpu ", buffer_id)
      else:
        do_log(parallel_rank, "trying to recv on cuda ", buffer_id)
        reqs[req_num].wait()
        req_num += 1
        do_log(parallel_rank, "    successfully recved on cuda ", buffer_id)
      if id2obj_dict[buffer_id]["occupied_range"][1] == -1:
        id2obj_dict[buffer_id]["occupied_range"][0] = 0
        id2obj_dict[buffer_id]["occupied_range"][1] = 1
      else:
        id2obj_dict[buffer_id]["occupied_range"][1] = (id2obj_dict[buffer_id]["occupied_range"][1]+1)%copy_count
      c_p_queue.put(buffer_id)

      do_log(parallel_rank, "    successfully wrote ", buffer_id)

_PARENT_TO_CHILD_ITEM_LIST = []
_PARENT_TO_CHILD_ITEM_OFFSET = 0
_PARENT_TO_CHILD_INSTRUCT_COUNT = 0
def get_from_parent_process(p_c_queue, p2c_pipe, id2obj_dict, parallel_rank):
  global _PARENT_TO_CHILD_ITEM_LIST, _PARENT_TO_CHILD_ITEM_OFFSET
  global _PARENT_TO_CHILD_INSTRUCT_COUNT
  # when all items in _PARENT_TO_CHILD_ITEM_OFFSET are consumed, get from p_c_queue.
  while True:
    if _PARENT_TO_CHILD_ITEM_OFFSET == len(_PARENT_TO_CHILD_ITEM_LIST):
      full_queue_size = p_c_queue.qsize()
      _PARENT_TO_CHILD_ITEM_LIST = []
      _PARENT_TO_CHILD_ITEM_OFFSET = 0
      _PARENT_TO_CHILD_INSTRUCT_COUNT = 0
        
      for i in range(full_queue_size):
        item = p_c_queue.get(timeout=20)
        if isinstance(item, str):
          if item == "initialize_dict":
            dict_item = p2c_pipe.recv()
            buffer_id = len(id2obj_dict)
            id2obj_dict[buffer_id] = dict_item
            do_log(parallel_rank, "updating buffer id {} containing".format(buffer_id), dict_item.keys())
            continue
          _PARENT_TO_CHILD_INSTRUCT_COUNT += 1
        _PARENT_TO_CHILD_ITEM_LIST.append(item)
    
    while _PARENT_TO_CHILD_ITEM_OFFSET < len(_PARENT_TO_CHILD_ITEM_LIST):
      this_item = _PARENT_TO_CHILD_ITEM_LIST[_PARENT_TO_CHILD_ITEM_OFFSET]
      if isinstance(this_item, str):
        if this_item == "print dict":
          do_log(parallel_rank, "parent calls for dict printing: \n", id2obj_dict)
          _PARENT_TO_CHILD_ITEM_OFFSET += 1
          _PARENT_TO_CHILD_INSTRUCT_COUNT -= 1
      else:
        _PARENT_TO_CHILD_ITEM_OFFSET += 1
        return this_item, \
          len(_PARENT_TO_CHILD_ITEM_LIST) - _PARENT_TO_CHILD_ITEM_OFFSET - _PARENT_TO_CHILD_INSTRUCT_COUNT

def sender_comm_async_op(buffer_tensor, comm_group, method="broadcast", batch=False):
  global _COMM_METHOD
  method = _COMM_METHOD
  if method == "broadcast":
    assert not batch, "batchified broadcast is not supported by torch. only isend/recv method is allowed to use it."
    src = get_split_model_parallel_forward_ranks()[0]
    return torch.distributed.broadcast(buffer_tensor, src=src, group=comm_group, async_op=True)
  elif method == "isend/recv":
    if batch:
      return torch.distributed.P2POp(torch.distributed.isend, buffer_tensor, 3, group=comm_group)
    else:
      return torch.distributed.isend(buffer_tensor, 3, group=comm_group)
  else:
    assert 0, "sender comm op not supported: {}".format(method)


def recver_comm_async_op(buffer_tensor, comm_group, method="broadcast", batch=False):
  global _COMM_METHOD
  method = _COMM_METHOD
  if method == "broadcast":
    assert not batch, "batchified broadcast is not supported by torch. only isend/recv method is allowed to use it."
    src = get_split_model_parallel_forward_ranks()[0]
    return torch.distributed.broadcast(buffer_tensor, src=src, group=comm_group, async_op=True)
  elif method == "isend/recv":
    if batch:
      # note, the return value is different from other choices. 
      # it returns op(consumed by dist.batch_isend_irecv), others return req
      return torch.distributed.P2POp(torch.distributed.irecv, buffer_tensor, 2, comm_group)
    else:
      return torch.distributed.irecv(buffer_tensor, 2, group=comm_group)
  else:
    assert 0, "recver comm op not supported: {}".format(method)