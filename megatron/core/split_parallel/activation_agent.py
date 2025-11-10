from functools import reduce
import operator
from typing import Optional, List, Union, Callable, Tuple

import torch

from megatron import get_args
from megatron.core.parallel_state import (
    get_split_model_parallel_rank,
    get_split_model_parallel_world_size,
    get_global_memory_buffer,
    set_split_model_parallel_warmup,
    get_split_model_parallel_forward_ranks,
    get_split_model_parallel_backward_ranks,
    get_split_model_parallel_group_cpu,
    get_split_model_parallel_group,
    get_split8_rank0_broadcast_group,
    get_split8_rank0_broadcast_group_cpu,
    get_split8_rank1_broadcast_group,
    is_rank_in_split_forward_ranks,
    is_rank_in_split_backward_ranks,
)

from megatron.core.tensor_parallel.logging import (
    do_log,
    store_mid_tensor,
    do_log_with_rank,
)

import time

# Types
Shape = Union[List[int], torch.Size]
_ACTIVATION_AGENT = None
_WARMUP_ACTIVATION_AGENT = False
_WEIGHT_AGENT = None
_BUFFER_FOR_SPLIT8 = None

_DOING_RECOMPUTATION = False


def set_doing_recomputation(val):
    global _DOING_RECOMPUTATION
    _DOING_RECOMPUTATION = val


def get_doing_recomputation():
    global _DOING_RECOMPUTATION
    return _DOING_RECOMPUTATION


class WeightAgent:
    def __init__(self):
        self.bucket_major_version_max = 0
        self.bucket_major_version = -1
        self.bucket_minor_version = 0
        self.child_fully_initialized = False
        self.bucket_tamed = False
        # schedule_state=True to enable sync_bucket.
        self.schedule_state = False
        self.last_schedule_reqs = []
        self.check_buffer_list = []

        self.split8 = get_split_model_parallel_world_size() == 8
        self.split4 = not self.split8
        self.tracker_id_list = [0, 1, 2] if self.split4 else [0, 1, 2, 3, 4, 5]

    def get_empty_weight(
        self, dtype, shape, device=torch.device("cpu"), tracker_id=None
    ):
        tensor_name = (self.bucket_major_version, self.bucket_minor_version, tracker_id)
        # ensure minor version unique for the first layer.
        self.bucket_minor_version += 1
        bucket_name = ("bucket", self.bucket_major_version, tracker_id)
        tensor = get_global_memory_buffer().get_tensor_in_bucket(
            list(shape), dtype, tensor_name, bucket_name, device=device, mode="weight"
        )
        return tensor

    def next_layer(self):
        if self.bucket_major_version != -1 and not self.bucket_tamed:
            if is_rank_in_split_forward_ranks():
                tracker_ids = self.tracker_id_list
            else:
                tracker_ids = [None]
            for tracker_id in tracker_ids:
                bucket_name = ("bucket", self.bucket_major_version, tracker_id)
                get_global_memory_buffer().tame_bucketed_tensor(
                    bucket_name, mode="weight"
                )
            self.bucket_tamed = True

        if not self.child_fully_initialized:
            self.bucket_major_version += 1
            if self.bucket_major_version > self.bucket_major_version_max:
                self.bucket_major_version_max += 1
        else:
            if self.bucket_major_version < self.bucket_major_version_max:
                self.bucket_major_version += 1
            else:
                self.bucket_major_version = 0

    def change_schedule_state(self, val):
        self.child_fully_initialized = True
        self.schedule_state = val
        if val == True:
            self.bucket_major_version = -1
        else:
            self.wait_last_schedule()

    def schedule_bucket(self):
        if self.schedule_state == True:
            self.wait_last_schedule()
            # if is last layer, do not sync_next_bucket
            if self.bucket_major_version != self.bucket_major_version_max:
                self.sync_next_bucket()
            if self.bucket_major_version == 0:
                if is_rank_in_split_backward_ranks():
                    self.wait_last_schedule()
                    # in case self.bucket_major_version_max==0, set this.
                    if self.bucket_major_version != self.bucket_major_version_max:
                        self.sync_next_bucket()

    def wait_last_schedule(self):
        for req_num, req in enumerate(self.last_schedule_reqs):
            req.wait()

        for check_buffer_item in self.check_buffer_list:
            # @audit-print
            bucket_name_str = ""
            for name_seg in check_buffer_item[0]:
                bucket_name_str = bucket_name_str + str(name_seg) + "_"
            store_mid_tensor(
                bucket_name_str, check_buffer_item[1], data_category="weight_agent"
            )
        self.last_schedule_reqs = []
        self.check_buffer_list = []

    def sync_next_bucket(self):
        self.next_layer()
        group = get_split_model_parallel_group()
        if is_rank_in_split_backward_ranks():
            bucket_name = ("bucket", self.bucket_major_version, None)
            dst_rank = get_split_model_parallel_forward_ranks()
            buffer_dict = get_global_memory_buffer().get_full_tensor_in_bucket(
                bucket_name
            )
            assert len(buffer_dict) == 1
            for dtype, buffer in buffer_dict.items():
                send_ops = [
                    torch.distributed.P2POp(
                        torch.distributed.isend, buffer, dst_rank[x], group=group
                    )
                    for x in dst_rank
                ]
                self.check_buffer_list.append([bucket_name, buffer])
            with torch.no_grad():
                self.last_schedule_reqs = torch.distributed.batch_isend_irecv(send_ops)
        else:
            # @note here we assume tracker_id is 0,1,2. this is valid temporarily.
            recv_ops = []
            for tracker_id in self.tracker_id_list:
                bucket_name = ("bucket", self.bucket_major_version, tracker_id)
                src_rank = get_split_model_parallel_backward_ranks()[tracker_id]
                buffer_dict = get_global_memory_buffer().get_full_tensor_in_bucket(
                    bucket_name
                )
                assert len(buffer_dict) == 1
                for dtype, buffer in buffer_dict.items():
                    recv_ops.append(
                        torch.distributed.P2POp(
                            torch.distributed.irecv, buffer, src_rank, group=group
                        )
                    )
                    self.check_buffer_list.append([bucket_name, buffer])
            with torch.no_grad():
                self.last_schedule_reqs = torch.distributed.batch_isend_irecv(recv_ops)


class ActivationAgent:
    """
    When a layer produces a tensor to be send, it is passed to ActivationAgent with a buffer name, it will be sent to the partner agent. the agent owns a subprocess(on init), which share tensor buffer with its parentprocess.
    """

    def __init__(self, init_only=False):
        args = get_args()
        self.id2obj_dict = {}
        self.child_fully_initialized = False
        self.copy_count = -1
        self.bucket_major_version = -1
        self.bucket_minor_version = 0
        self.bucket_major_version_max = -1
        self.bucket_implicit_minor_list = [[]]
        self.bucket_implicit_minor_cursor = [0, 0]
        self.bucket_tamed = False

        # [wqq] for split8
        self.hidden_states_size = torch.Size(
            [3 * args.micro_batch_size * args.seq_length * args.hidden_size]
        )
        self.hidden_states_size_double = torch.Size(
            [2 * 3 * args.micro_batch_size * args.seq_length * args.hidden_size]
        )
        self.waiting_bucket_name = None
        self.split8 = get_split_model_parallel_world_size() == 8
        self.split8buffer = get_buffer_for_split8(self.split8)

    def implicit_set_tensor(self, tensor_name, tensor_prototype, copy_count=None):
        if not self.child_fully_initialized and not get_doing_recomputation():
            implicit_tensor_id = self.add_tensor_buffer_like(
                tensor_name, tensor_prototype, copy_count=copy_count
            )
            if len(self.bucket_implicit_minor_list) < implicit_tensor_id[0] + 1:
                self.bucket_implicit_minor_list.append([])
            assert len(self.bucket_implicit_minor_list) == implicit_tensor_id[0] + 1
            assert self.bucket_major_version == implicit_tensor_id[0]
            this_bucket_implicit_minor = self.bucket_implicit_minor_list[
                self.bucket_major_version
            ]
            this_bucket_implicit_minor.append(implicit_tensor_id)
        else:
            implicit_tensor_id = self.add_tensor_buffer_like(
                tensor_name, tensor_prototype, copy_count=copy_count
            )
            this_bucket_implicit_minor = self.bucket_implicit_minor_list[
                self.bucket_major_version
            ]
            implicit_tensor_id_stored = this_bucket_implicit_minor[
                self.bucket_implicit_minor_cursor[1]
            ]
            assert (
                implicit_tensor_id_stored == implicit_tensor_id
            ), "comparing {} & {}".format(implicit_tensor_id_stored, implicit_tensor_id)
            self.bucket_implicit_minor_cursor[1] = (
                self.bucket_implicit_minor_cursor[1] + 1
            ) % len(this_bucket_implicit_minor)

        do_log(
            get_split_model_parallel_rank(),
            "implicit with {} already".format(len(this_bucket_implicit_minor)),
        )
        self.set_tensor(implicit_tensor_id, tensor_prototype)
        return implicit_tensor_id

    def implicit_remote_get_tensor(self):
        if self.bucket_implicit_minor_cursor[0] != self.bucket_major_version:
            self.bucket_implicit_minor_cursor = [self.bucket_major_version, 0]
        this_bucket_implicit_minor = self.bucket_implicit_minor_list[
            self.bucket_implicit_minor_cursor[0]
        ]

        do_log(
            get_split_model_parallel_rank(),
            "implicit getting {} with len {}".format(
                self.bucket_implicit_minor_cursor, len(this_bucket_implicit_minor)
            ),
        )

        implicit_tensor_id = this_bucket_implicit_minor[
            self.bucket_implicit_minor_cursor[1]
        ]
        self.bucket_implicit_minor_cursor[1] += 1

        return self.remote_get_tensor(implicit_tensor_id)

    def add_tensor_buffer_like(self, tensor_name, tensor_prototype, copy_count=None):
        if copy_count == None:
            copy_count = 2 if is_rank_in_split_forward_ranks() else 1
        self.copy_count = copy_count
        if not isinstance(tensor_prototype, dict):
            tensor_prototype_dict = {None: tensor_prototype}
        else:
            tensor_prototype_dict = tensor_prototype

        tensor_id_separate = {}
        for label, proto in tensor_prototype_dict.items():
            buffer_shape = proto.shape
            buffer_dtype = proto.dtype
            buffer_device = (
                None if proto.device != torch.device("cpu") else torch.device("cpu")
            )
            tensor_id_separate[label] = self.add_tensor_buffer(
                tensor_name,
                buffer_shape,
                buffer_dtype,
                copy_count,
                buffer_device=buffer_device,
            )

        tensor_id = self.assign_id(tensor_id_separate)
        return tensor_id

    def add_tensor_buffer(
        self, tensor_name, buffer_shape, buffer_dtype, copy_count, buffer_device=None
    ):
        """
        call on layer init. preallocate data_buffer from GlobalMemoryBuffer. copy_count can now be manually set.
        the same tensor_name may be repeatedly used by different layers, so a tag is returned to help the layers to know who got which tensor slots, and it somehow seems tensor_name itself is NOT NEEDED at all. a method is needed to distinguish slots with the tag. a method is needed to ensure the uniqueness of the tag.
        """
        if self.child_fully_initialized:
            return self.assign_id(None)

        # allocate tensor
        tensor_buffer_list = []
        # occupied range: occupied_range[0] to occupied_range[1] is occupied by some tensors.
        # if occupied_range[0] > occupied_range[1], it means occupied_range[0] to copy_count and 0 to occupied_range[1].
        # note, if labeled like this, the position `occupied_range[0] - 1 % copy_count` must be empty.
        occupied_range = -torch.ones(2, dtype=torch.int32)
        valid_to_schedule = torch.zeros(copy_count, dtype=torch.bool)
        # ? should the timer be placed on cpu or on gpu?
        timer = torch.zeros(copy_count, dtype=torch.float32)
        occupied_range.share_memory_()
        valid_to_schedule.share_memory_()
        timer.share_memory_()
        buffer_item = {
            "buffer": tensor_buffer_list,
            "timer": timer,
            "occupied_range": occupied_range,
            "valid_to_schedule": valid_to_schedule,
        }

        # notice, the third arg of get_global_memory_buffer().get_tensor(...) is name,
        # and the name need to be different for each different buffer. thus, we place it here to utilize buffer_id.
        for i in range(copy_count):
            temp_buffer_id = len(self.id2obj_dict)
            # @audit-ok tensor_buffer should be generated so that it generates a continuous buffer for the same bucket.
            tensor_buffer = get_global_memory_buffer().get_tensor_in_bucket(
                list(buffer_shape),
                buffer_dtype,
                (temp_buffer_id, i),
                (self.bucket_major_version, i),
                device=buffer_device,
            )
            tensor_buffer.share_memory_()
            tensor_buffer_list.append(tensor_buffer)

        # assign_id
        buffer_id = self.assign_id(buffer_item)

        return buffer_id

    def set_tensor(self, tensor_id, tensor_value):
        self.dispatch_operation(tensor_id, self.set_tensor_inner, tensor_value)

    def get_empty_tensor(self, tensor_id, tensor_shape):
        return self.dispatch_operation(
            tensor_id, self.get_empty_tensor_inner, tensor_shape
        )

    def remote_get_tensor(self, tensor_id):
        return self.dispatch_operation(tensor_id, self.remote_get_tensor_inner)

    def takeover_tensor(self, tensor_id):
        self.dispatch_operation(tensor_id, self.takeover_tensor_inner)

    def abandon_tensor(self, tensor_id):
        self.dispatch_operation(tensor_id, self.abandon_tensor_inner)

    def abandon_this_bucket(self):
        minor = 0
        while True:
            check_tensor_id = (self.bucket_major_version, minor)
            if check_tensor_id not in self.id2obj_dict:
                break
            elif "buffer" in self.id2obj_dict[check_tensor_id]:
                minor += 1
                continue
            else:
                self.abandon_tensor(check_tensor_id)
                minor += 1

    def dispatch_operation(self, tensor_id, inner_function, *args):
        do_schedule_post = False
        do_schedule_pre = False
        if (
            inner_function == self.set_tensor_inner
            or inner_function == self.takeover_tensor_inner
        ):
            do_schedule_post = True
        elif inner_function == self.remote_get_tensor_inner:
            do_schedule_pre = True

        buffer_item = self.id2obj_dict[tensor_id]
        if None in buffer_item.keys():
            if do_schedule_pre == True:
                self.schedule_next_activation_sendrecv()

            # the target is a single tensor, buffer_item is like {None: tensor_id_inner}
            tensor_id_inner = buffer_item[None]
            do_log(
                get_split_model_parallel_rank(),
                "trying to do {} to {}.".format(
                    inner_function.__name__, tensor_id_inner
                ),
            )
            ret = inner_function(tensor_id_inner, *args)
            do_log(
                get_split_model_parallel_rank(),
                "succeeded doing {} to {}.".format(
                    inner_function.__name__, tensor_id_inner
                ),
            )

            if do_schedule_post == True:
                self.schedule_next_activation_sendrecv()
        else:
            # the target is a dict, buffer_item is like {label_1: tensor_id_inner, label_2: tensor_id_inner}
            ret = {}
            for label in buffer_item:
                if do_schedule_pre == True:
                    self.schedule_next_activation_sendrecv()

                tensor_id_inner = buffer_item[label]
                args_inner = []
                for arg in args:
                    args_inner.append(arg[label])
                do_log(
                    get_split_model_parallel_rank(),
                    "trying to do {} to {}.".format(
                        inner_function.__name__, tensor_id_inner
                    ),
                )
                ret_inner = inner_function(tensor_id_inner, *tuple(args_inner))
                do_log(
                    get_split_model_parallel_rank(),
                    "succeeded doing {} to {}.".format(
                        inner_function.__name__, tensor_id_inner
                    ),
                )
                ret[label] = ret_inner

                if do_schedule_post == True:
                    self.schedule_next_activation_sendrecv()
        return ret

    def set_tensor_inner(self, tensor_id, tensor_value):
        """
        call on layer forward of forward-GPU. set the tensor_value to tensor_id.
        """
        # @audit-print
        store_mid_tensor("set_tensor", tensor_value, data_category="agent")
        if get_split_model_parallel_rank() == 0:
            shapes = None
            dtypes = None
            if getattr(tensor_value, "shape"):
                shapes = tensor_value.shape
            if getattr(tensor_value, "dtype"):
                dtypes = tensor_value.dtype

            do_log(f"set tensor inner: id:{tensor_id},val:type:{dtypes},shape:{shapes}")
        buffer_item = self.id2obj_dict[tensor_id]

        empty_buffer_slot_index = self.get_empty_buffer_slot(buffer_item)
        print(
            f"[rank {get_split_model_parallel_rank()}](set): ({tensor_id}) : (size|{buffer_item['buffer'][empty_buffer_slot_index].shape})"
        )
        buffer_item["buffer"][empty_buffer_slot_index].copy_(tensor_value)
        buffer_item["timer"][empty_buffer_slot_index] = time.time()
        buffer_item["valid_to_schedule"][empty_buffer_slot_index] = True
        # notice, "occupied_range" need to be changed last, or it will change the value of empty_buffer_slot_index
        if buffer_item["occupied_range"][1] == -1:
            buffer_item["occupied_range"][0] = 0
            buffer_item["occupied_range"][1] = 1
        else:
            buffer_item["occupied_range"][1] = (
                buffer_item["occupied_range"][1] + 1
            ) % buffer_item["timer"].shape[0]

        # @audit-print
        bucket_name = (self.bucket_major_version, empty_buffer_slot_index.item())
        if (
            bucket_name not in get_global_memory_buffer().tamed
            or get_global_memory_buffer().tamed[bucket_name]
        ):
            result_tensor_buffer = get_global_memory_buffer().get_full_tensor_in_bucket(
                bucket_name
            )
            store_mid_tensor(
                "set_tensor_result", result_tensor_buffer, data_category="agent"
            )
        else:
            do_log(
                get_split_model_parallel_rank(),
                "when set tensor inner, {} not in {}".format(
                    bucket_name, get_global_memory_buffer().tamed
                ),
            )

        return empty_buffer_slot_index

    def get_empty_tensor_inner(self, tensor_id, tensor_shape):
        """
        call on layer forward of forward-GPU. return an empty tensor, which can be used to fill by the forwarding process.
        """
        buffer_item = self.id2obj_dict[tensor_id]
        empty_buffer_slot_index = self.get_empty_buffer_slot(buffer_item)
        copy_count = buffer_item["timer"].shape[0]
        ret_tensor = buffer_item["buffer"][empty_buffer_slot_index]

        if buffer_item["occupied_range"][1] == -1:
            buffer_item["occupied_range"][0] = 0
            buffer_item["occupied_range"][1] = 1
        else:
            buffer_item["occupied_range"][1] = (
                buffer_item["occupied_range"][1] + 1
            ) % copy_count
        return ret_tensor

    def remote_get_tensor_inner(self, tensor_id):
        """
        call on layer forward of backward-GPU at recomputation time.
        the remote tensor is by default the tensor at the index of `occupied_range[0]`.
        """
        buffer_item = self.id2obj_dict[tensor_id]
        get_buffer_slot_index = buffer_item["occupied_range"][0]
        assert (
            buffer_item["occupied_range"][0] != -1
        ), f"[rank {get_split_model_parallel_rank()}]: how can this buffer be empty?"
        print(
            f"[rank {get_split_model_parallel_rank()}]: ({tensor_id}) : (size|{buffer_item['buffer'][get_buffer_slot_index].shape})"
        )
        return buffer_item["buffer"][get_buffer_slot_index]

    def takeover_tensor_inner(self, tensor_id):
        """
        call on layer forward of forward-GPU. this must happen to a tensor from `get_empty_tensor`.
        the taken over tensor is by default the tensor at the index of `(occupied_range[1]-1)%copy_count`.
        """
        buffer_item = self.id2obj_dict[tensor_id]
        copy_count = buffer_item["timer"].shape[0]
        takenover_buffer_slot_index = (
            buffer_item["occupied_range"][1] - 1
        ) % copy_count
        buffer_item["timer"][takenover_buffer_slot_index] = time.time()
        buffer_item["valid_to_schedule"][takenover_buffer_slot_index] = True

    def abandon_tensor_inner(self, tensor_id):
        """
        call on layer backward of backward-GPU. this must happen to a tensor from `remote_get_tensor`.
        the abandoned tensor is by default the tensor at the index of `occupied_range[0]`.
        """
        buffer_item = self.id2obj_dict[tensor_id]
        get_buffer_slot_index = buffer_item["occupied_range"][0]
        copy_count = buffer_item["timer"].shape[0]
        buffer_item["occupied_range"][0] = (
            buffer_item["occupied_range"][0] + 1
        ) % copy_count
        # if sending the last element, use -1 to represent it is empty.
        if buffer_item["occupied_range"][0] == buffer_item["occupied_range"][1]:
            buffer_item["occupied_range"][:] = -1
        return True

    def trigger_schedule(self, clear_history=False):
        """
        create a subprocess and run schedule_buffer_transfer.

        if clear_history: remove all labels, namely timer, occupied_range and valid_to_schedule.
          not recommended, because history may contain important variables, typically for non-stand-alone warmup.
        """
        self.child_fully_initialized = True
        self.next_scheduled_activation = (self.bucket_major_version_max, 0)
        self.waiting_req_list = []
        self.waiting_req_ids = []
        if is_rank_in_split_forward_ranks():
            self.activation_in_stock = 0
        else:
            self.activation_in_stock = -1

        self.finalize_batch = False
        self.no_next_schedule_for_this_batch = False

        self.bucket_minor_version = 0
        self.bucket_implicit_minor_cursor = [0, 0]

        self.schedule_next_activation_sendrecv()

    def finalize_schedule(self):
        """
        a special finalize function.
        for sender, force send all elements, and then return.
        for recver, stop recving after next recving element 0.
        """
        self.finalize_batch = True
        if is_rank_in_split_forward_ranks():
            while True:
                ret = self.schedule_next_activation_sendrecv()
                if ret == "last_call":
                    break

    def schedule_next_activation_sendrecv(self):
        if self.split8:
            loop = 11
        else:
            loop = 8
        global _WARMUP_ACTIVATION_AGENT
        if _WARMUP_ACTIVATION_AGENT:
            return
        elif self.activation_in_stock > 0:
            do_log(
                get_split_model_parallel_rank(),
                f"activation in stock is {self.activation_in_stock}",
            )
            self.activation_in_stock -= 1
            return
        elif self.activation_in_stock == -1:
            # recver warmup->normal. force trigger once to get `loop` elements. start normal schedule from the next iteration.
            do_log(
                get_split_model_parallel_rank(),
                f"activation in stock is {self.activation_in_stock}",
            )
            self.activation_in_stock = 0
        elif self.activation_in_stock == 0:
            # have/need `loop` elements. ready to send/recv.
            do_log(
                get_split_model_parallel_rank(),
                f"activation in stock is {self.activation_in_stock}",
            )
            self.activation_in_stock = loop - 1
        else:
            assert 0, f"how could activation_in_stock be {self.activation_in_stock}?"

        self.wait_last_schedule()

        if self.no_next_schedule_for_this_batch:
            self.no_next_schedule_for_this_batch = False
            return "last_call"
        else:
            cross_batch = self.do_next_schedule(loop)
            if cross_batch:
                do_log(get_split_model_parallel_rank(), "crossing batch!")
            if self.finalize_batch and cross_batch:
                do_log(get_split_model_parallel_rank(), "last crossing batch!")
                self.no_next_schedule_for_this_batch = True
            return None

    def wait_last_schedule(self):
        args = get_args()
        # @audit-ok
        do_log_with_rank("start wait last schedule")
        for req in self.waiting_req_list:
            req.wait()
        do_log_with_rank("end wait last schedule")

        # for split8 concat
        if self.split8:
            if is_rank_in_split_backward_ranks():
                if self.waiting_bucket_name is not None:
                    do_log_with_rank("do twice hidden state concat on backward rank")
                    buffer0 = self.split8buffer.concat_buffer_piece0.view(
                        3, args.seq_length, args.micro_batch_size, args.hidden_size
                    )
                    buffer1 = self.split8buffer.concat_buffer_piece1.view(
                        3, args.seq_length, args.micro_batch_size, args.hidden_size
                    )
                    self.split8buffer.concat_buffer[
                        :, :, : args.micro_batch_size, :
                    ] = buffer0
                    self.split8buffer.concat_buffer[
                        :, :, args.micro_batch_size :, :
                    ] = buffer1
                    flattened = self.split8buffer.concat_buffer.view(-1)
                    full_tensor_dict = (
                        get_global_memory_buffer().get_full_tensor_in_bucket(
                            self.waiting_bucket_name
                        )
                    )
                    full_tensor_dict[torch.float16].copy_(flattened)
                    self.waiting_bucket_name = None

        for req_id in self.waiting_req_ids:
            buffer_item = self.id2obj_dict[req_id]
            copy_count = len(buffer_item["buffer"])

            # @audit-print

            if is_rank_in_split_forward_ranks():
                # @audit-print
                buffer_slot_index = buffer_item["occupied_range"][0]
                buffer_tensor = buffer_item["buffer"][buffer_slot_index]
                store_mid_tensor(
                    str(buffer_tensor.dtype) + "_finished_",
                    buffer_tensor,
                    data_category="agent",
                )
                buffer_item["occupied_range"][0] = (
                    buffer_item["occupied_range"][0] + 1
                ) % copy_count
                if buffer_item["occupied_range"][0] == buffer_item["occupied_range"][1]:
                    buffer_item["occupied_range"][:] = -1
            else:
                # @audit-print
                buffer_slot_index = buffer_item["occupied_range"][1]
                buffer_tensor = buffer_item["buffer"][buffer_slot_index]
                store_mid_tensor(
                    str(buffer_tensor.dtype) + "_finished_",
                    buffer_tensor,
                    data_category="agent",
                )
                buffer_item["occupied_range"][1] = (
                    buffer_item["occupied_range"][1] + 1
                ) % copy_count

            # @audit-print
            do_log(get_split_model_parallel_rank(), f"successfully send/recv {req_id}.")
        self.waiting_req_ids = []
        self.waiting_req_list = []

    def do_next_schedule(self, loop):
        scheduled_id_list = []
        scheduled_id = self.next_scheduled_activation

        cross_batch = False
        cross_bucket = False
        while not cross_bucket:
            if "buffer" not in self.id2obj_dict[scheduled_id]:
                scheduled_id, this_cross_bucket, this_cross_batch = self.next_send_id(
                    scheduled_id
                )
                cross_bucket = cross_bucket or this_cross_bucket
                cross_batch = cross_batch or this_cross_batch
            assert "buffer" in self.id2obj_dict[scheduled_id], (
                "two neighboring slot are indexing slots. this should not be allowed. "
                "the two slot id are {} and {}. currently decided to send {}".format(
                    scheduled_id + 1, scheduled_id, scheduled_id_list
                )
            )
            if not cross_bucket:
                scheduled_id_list.append(scheduled_id)
                scheduled_id, this_cross_bucket, this_cross_batch = self.next_send_id(
                    scheduled_id
                )
                cross_bucket = cross_bucket or this_cross_bucket
                cross_batch = cross_batch or this_cross_batch
        assert len(scheduled_id_list) == loop, "Not compatible! {} & {}".format(
            scheduled_id_list, loop
        )

        do_log(
            get_split_model_parallel_rank(), "going to send/recv ids", scheduled_id_list
        )
        self.next_scheduled_activation = scheduled_id

        bucket_slot_index = None
        bucket_major_version = None
        for scheduled_id in scheduled_id_list:
            buffer_item = self.id2obj_dict[scheduled_id]
            if is_rank_in_split_forward_ranks():
                assert (
                    buffer_item["occupied_range"][0] != -1
                ), f"sending id {scheduled_id}, but found the buffer empty."
                buffer_slot_index = buffer_item["occupied_range"][0]
            else:
                assert (
                    buffer_item["occupied_range"][0] != buffer_item["occupied_range"][1]
                    or buffer_item["occupied_range"][0] == -1
                ), f"recving id {scheduled_id}, but found the buffer full."
                if buffer_item["occupied_range"][0] == -1:
                    buffer_item["occupied_range"][:] = 0
                buffer_slot_index = buffer_item["occupied_range"][1]
            # examine all slot indices are the same
            if bucket_slot_index == None:
                bucket_slot_index = buffer_slot_index
                bucket_major_version = scheduled_id[0]
            else:
                assert bucket_slot_index == buffer_slot_index
                assert bucket_major_version == scheduled_id[0]

            self.waiting_req_ids.append(scheduled_id)

        # @audit-ok for each (bucket_name, dtype), there will be only one buffer_tensor, and only one req
        # @note is it possible that device can change?
        def do_broadcast_for_bucket(bucket_buffer_tensor, dtype, bucket_name=None):
            bucket_buffer_device = bucket_buffer_tensor.device
            do_log(get_split_model_parallel_rank(), "      dtype {}".format(dtype))
            # @audit-print
            store_mid_tensor(
                str(dtype) + "_", bucket_buffer_tensor, data_category="agent"
            )

            src_rank = get_split_model_parallel_forward_ranks()
            if bucket_buffer_device == torch.device("cpu"):
                if self.split8:
                    group = [get_split8_rank0_broadcast_group_cpu(), None]
                else:
                    group = get_split_model_parallel_group_cpu()
            else:
                if self.split8:
                    group = [
                        get_split8_rank0_broadcast_group(),
                        get_split8_rank1_broadcast_group(),
                    ]
                else:
                    group = get_split_model_parallel_group()
            if self.split8:
                rank = get_split_model_parallel_rank()
                if bucket_buffer_tensor.shape == self.hidden_states_size_double:
                    do_log_with_rank(
                        "do twice broadcast (hidden state) recv on backward rank"
                    )
                    assert is_rank_in_split_backward_ranks()
                    req1 = torch.distributed.broadcast(
                        self.split8buffer.concat_buffer_piece0,
                        src=src_rank[0],
                        group=group[0],
                        async_op=True,
                    )
                    req2 = torch.distributed.broadcast(
                        self.split8buffer.concat_buffer_piece1,
                        src=src_rank[1],
                        group=group[1],
                        async_op=True,
                    )
                    self.waiting_req_list.append(req1)
                    self.waiting_req_list.append(req2)
                    assert bucket_name is not None
                    assert self.waiting_bucket_name is None
                    self.waiting_bucket_name = bucket_name
                elif bucket_buffer_tensor.shape == self.hidden_states_size:
                    do_log_with_rank("do broadcast (hidden state) send on forward rank")
                    assert is_rank_in_split_forward_ranks()
                    req = torch.distributed.broadcast(
                        bucket_buffer_tensor,
                        src=src_rank[rank],
                        group=group[rank],
                        async_op=True,
                    )
                    self.waiting_req_list.append(req)
                else:
                    if rank == 0:
                        do_log_with_rank(
                            "do broadcast (rng state) send on forward rank"
                        )
                        req = torch.distributed.broadcast(
                            bucket_buffer_tensor,
                            src=src_rank[rank],
                            group=group[rank],
                            async_op=True,
                        )
                        self.waiting_req_list.append(req)
                    elif rank != 1:
                        do_log_with_rank(
                            "do broadcast (rng state) recv on backward rank"
                        )
                        req = torch.distributed.broadcast(
                            bucket_buffer_tensor,
                            src=src_rank[0],
                            group=group[0],
                            async_op=True,
                        )
                        self.waiting_req_list.append(req)
            else:
                do_log_with_rank("do broadcast with shape {bucket_buffer_tensor.shape}")
                req = torch.distributed.broadcast(
                    bucket_buffer_tensor, src=src_rank[0], group=group, async_op=True
                )
                self.waiting_req_list.append(req)

        bucket_name = (bucket_major_version, bucket_slot_index.item())
        do_log(
            get_split_model_parallel_rank(),
            "    that is, bucket_name {}".format(bucket_name),
        )
        full_tensor_dict = get_global_memory_buffer().get_full_tensor_in_bucket(
            bucket_name
        )
        # make sure float-like buffers are transfered last. this is to avoid false blockings to the default stream.
        for dtype in full_tensor_dict:
            if (
                dtype == torch.float16
                or dtype == torch.float32
                or dtype == torch.float64
            ):
                continue
            do_broadcast_for_bucket(full_tensor_dict[dtype], dtype)
        for dtype in full_tensor_dict:
            if (
                dtype == torch.float16
                or dtype == torch.float32
                or dtype == torch.float64
            ):
                do_broadcast_for_bucket(full_tensor_dict[dtype], dtype, bucket_name)
        return cross_batch

    def next_checkpoint_bucket(self, forward):
        # @audit-ok aggregate all fragmented pieces in the same bucket to a continuous piece.
        if self.bucket_major_version != -1 and not self.bucket_tamed:
            for copy_count in range(self.copy_count):
                bucket_name = (self.bucket_major_version, copy_count)
                get_global_memory_buffer().tame_bucketed_tensor(bucket_name)
            self.bucket_tamed = True

        if forward:
            if self.bucket_major_version_max <= self.bucket_major_version:
                if self.child_fully_initialized:
                    self.bucket_major_version = 0
                else:
                    self.bucket_major_version_max += 1
                    self.bucket_major_version += 1
            else:
                self.bucket_major_version += 1
        else:
            if self.bucket_major_version == 0:
                self.bucket_major_version = self.bucket_major_version_max
            else:
                self.bucket_major_version -= 1
        self.bucket_minor_version = 0
        self.bucket_implicit_minor_cursor = [self.bucket_major_version, 0]

    def next_send_id(self, this_send_id):
        """return value composes of three parts, a tensor_id and two flags telling if the next crossed bucket/batch."""
        this_send_major_version, this_send_minor_version = this_send_id
        next_send_minor_version = this_send_minor_version + 1
        if (this_send_major_version, next_send_minor_version) in self.id2obj_dict:
            return (this_send_major_version, next_send_minor_version), False, False
        else:
            cross_batch = this_send_major_version == 0
            next_send_major_version = (this_send_major_version - 1) % (
                self.bucket_major_version_max + 1
            )
            return (next_send_major_version, 0), True, cross_batch

    def assign_id(self, obj):
        tensor_id = (self.bucket_major_version, self.bucket_minor_version)
        self.bucket_minor_version += 1
        if not self.child_fully_initialized:
            self.id2obj_dict[tensor_id] = obj
        return tensor_id

    def get_empty_buffer_slot(self, buffer_item):
        copy_count = buffer_item["timer"].shape[0]
        occupied_range = buffer_item["occupied_range"]
        assert (
            occupied_range[0] != occupied_range[1] or occupied_range[0] == -1
        ), f"[rank {get_split_model_parallel_rank()}]: how can this buffer be full?"
        if occupied_range[0] == -1:
            occupied_range[:] = 0
        return occupied_range[1]


class Split8Buffer:
    def __init__(self, rank):
        if is_rank_in_split_forward_ranks(rank):
            return
        args = get_args()
        assert args.fp16 == True, "fp16 support only"
        self.concat_buffer_piece0 = torch.empty(
            (3 * args.micro_batch_size * args.seq_length * args.hidden_size),
            dtype=torch.float16,
            device=f"cuda:{rank}",
        )
        self.concat_buffer_piece1 = torch.empty(
            (3 * args.micro_batch_size * args.seq_length * args.hidden_size),
            dtype=torch.float16,
            device=f"cuda:{rank}",
        )
        self.concat_buffer = torch.empty(
            (3, args.seq_length, 2 * args.micro_batch_size, args.hidden_size),
            dtype=torch.float16,
            device=f"cuda:{rank}",
        )
        self.concat_buffer.requires_grad = False
        self.concat_buffer_piece0.requires_grad = False
        self.concat_buffer_piece1.requires_grad = False

        get_global_memory_buffer().record(
            (3 * args.micro_batch_size * args.seq_length * args.hidden_size),
            "concat buffer piece 0",
            False,
        )
        get_global_memory_buffer().record(
            (3 * args.micro_batch_size * args.seq_length * args.hidden_size),
            "concat buffer piece 1",
            False,
        )
        get_global_memory_buffer().record(
            (3, args.seq_length, 2 * args.micro_batch_size, args.hidden_size),
            "concat buffer",
            False,
        )


def init_agents(init_only=False):
    global _BUFFER_FOR_SPLIT8
    if get_split_model_parallel_world_size() == 8:
        _BUFFER_FOR_SPLIT8 = Split8Buffer(get_split_model_parallel_rank())
    else:
        _BUFFER_FOR_SPLIT8 = None
    global _ACTIVATION_AGENT
    _ACTIVATION_AGENT = ActivationAgent(init_only)
    global _WEIGHT_AGENT
    _WEIGHT_AGENT = WeightAgent()


def get_buffer_for_split8(split8=False):
    if not split8:
        return None
    assert _BUFFER_FOR_SPLIT8 is not None
    return _BUFFER_FOR_SPLIT8


def get_activation_agent():
    assert _ACTIVATION_AGENT != None
    return _ACTIVATION_AGENT


def set_activationagent_warmup(set_warmup):
    global _WARMUP_ACTIVATION_AGENT
    global _ACTIVATION_AGENT
    assert _ACTIVATION_AGENT != None

    _WARMUP_ACTIVATION_AGENT = set_warmup
    set_split_model_parallel_warmup(set_warmup)
    if set_warmup == False:
        _ACTIVATION_AGENT.trigger_schedule(clear_history=False)


def finalize_activationagent():
    global _ACTIVATION_AGENT
    assert _ACTIVATION_AGENT != None
    _ACTIVATION_AGENT.finalize_schedule()


def is_activationagent_warmup():
    return _WARMUP_ACTIVATION_AGENT


def get_weight_agent():
    assert _WEIGHT_AGENT != None
    return _WEIGHT_AGENT
