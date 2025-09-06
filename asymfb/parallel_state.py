import torch
from asymfb import get_args
from .global_vars import get_first_postprocess, get_doing_pre_post_process

class ParallelState:
    def __init__(self):
        # Some constant variables
        self.split_world_size = 4

        self.tensor_model_parallel_group = None
        self.split_model_parallel_group = None
        self.split_forward_group = None
        self.split_backward_group = None

        self.pipeline_model_parallel_group = None
        self.pipeline_global_ranks = None

    def initialize_model_parallel(self, pipeline_model_parallel_size):
        args = get_args()
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        num_pipeline_model_parallel_groups = world_size // pipeline_model_parallel_size
        num_split_model_parallel_groups = world_size // 4

        for i in range(num_split_model_parallel_groups):
            ranks = range(i * 4, (i + 1) * 4)
            group = torch.distributed.new_group(ranks)
            if rank in ranks:
                self.split_model_parallel_group = group
            
            rankx = [i * 4]
            ranks = range(i * 4 + 1, (i + 1) * 4)
            groux = torch.distributed.new_group(rankx)
            group = torch.distributed.new_group(ranks)
            if rank in ranks:
                self.tensor_model_parallel_group = group
            elif rank in rankx:
                self.tensor_model_parallel_group = groux

            ranks = range(i * 4 + 1, (i + 1) * 4)
            group = torch.distributed.new_group(ranks)
            if rank in ranks:
                self.split_backward_group = group

        for i in range(num_pipeline_model_parallel_groups):
            ranks = range(i, world_size, num_pipeline_model_parallel_groups)
            group = torch.distributed.new_group(ranks)
            if rank in ranks:
                self.pipeline_model_parallel_group = group
                self.pipeline_global_ranks = ranks
            if len(ranks) > 1:
                embedding_ranks = [ranks[0], ranks[-1]]
                position_embedding_ranks = [ranks[0]]
            else:
                embedding_ranks = ranks
                position_embedding_ranks = ranks

            group = torch.distributed.new_group(embedding_ranks)
            if rank in embedding_ranks:
                self.embedding_group = group
            if rank in ranks:
                self.embedding_global_ranks = embedding_ranks

            group = torch.distributed.new_group(position_embedding_ranks)
            if rank in position_embedding_ranks:
                self.position_embedding_group = group
            if rank in ranks:
                self.position_embedding_global_ranks = position_embedding_ranks

        all_data_parallel_group_ranks = []
        for i in range(pipeline_model_parallel_size):
            start_rank = i * num_pipeline_model_parallel_groups
            end_rank = (i + 1) * num_pipeline_model_parallel_groups
            for j in range(4):
                ranks = range(start_rank + j, end_rank, 4)
                all_data_parallel_group_ranks.append(list(ranks))
                group = torch.distributed.new_group(ranks)
                if rank in ranks:
                    self.data_parallel_group = group
                    self.data_parallel_global_ranks = ranks

        offset = rank // 4 * 4
        mgl = []
        for b in range(1,4):
            mranks = [offset, offset+b]
            mg = torch.distributed.new_group(mranks)
            mgl.append(mg)
        if rank == offset:
            self.split_mirror_group = mgl
        else:
            self.split_mirror_group = [mgl[rank-offset-1]]

    def model_parallel_is_initialized(self):
        if self.tensor_model_parallel_group == None or\
            self.split_model_parallel_group == None or\
            self.split_forward_group == None or\
            self.split_backward_group == None or\
            self.pipeline_model_parallel_group == None or\
            self.pipeline_global_ranks == None:
            return False
        return True
    
    def get_tensor_model_parallel_group(self):
        f = get_doing_pre_post_process()
        if f:
            return self.split_model_parallel_group
        else:
            return self.tensor_model_parallel_group
        

    def get_split_model_parallel_group(self):
        return self.split_model_parallel_group

    def get_split_model_parallel_world_size(self):
        return 4

    def get_split_model_parallel_src_rank(self):
        global_rank = torch.distributed.get_rank()
        local_world_size = self.get_split_model_parallel_world_size()
        return (global_rank // local_world_size) * local_world_size

    def get_tensor_model_parallel_src_rank(self):
        """Calculate the global rank corresponding to the first local rank
        in the tensor model parallel group."""
        global_rank = torch.distributed.get_rank()
        split_world_size = self.get_split_model_parallel_world_size()
        local_world_size = self.get_tensor_model_parallel_world_size()
        if local_world_size == 1:
            return global_rank
        elif local_world_size == split_world_size-1:
            return (global_rank // split_world_size) * split_world_size + 1
        elif local_world_size == split_world_size:
            return (global_rank // split_world_size) * split_world_size
        else:
            assert 0

    def get_pipeline_model_parallel_group(self):
        return self.pipeline_model_parallel_group

    def get_pipeline_model_parallel_rank(self):
        return torch.distributed.get_rank(group=self.pipeline_model_parallel_group)

    def get_pipeline_model_parallel_world_size(self):
        return len(self.pipeline_global_ranks)

    def is_pipeline_first_stage(self):
        return self.get_pipeline_model_parallel_rank() == 0

    def is_pipeline_last_stage(self):
        return self.get_pipeline_model_parallel_rank() == (
            self.get_pipeline_model_parallel_world_size() - 1)

    def get_pipeline_model_parallel_next_rank(self):
        rank_in_pipeline = self.get_pipeline_model_parallel_rank()
        world_size = self.get_pipeline_model_parallel_world_size()
        return self.pipeline_global_ranks[(rank_in_pipeline + 1) % world_size]


    def get_pipeline_model_parallel_prev_rank(self):
        rank_in_pipeline = self.get_pipeline_model_parallel_rank()
        world_size = self.get_pipeline_model_parallel_world_size()
        return self.pipeline_global_ranks[(rank_in_pipeline - 1) % world_size]

    def get_tensor_model_parallel_rank(self):
        return torch.distributed.get_rank(group=self.get_tensor_model_parallel_group())

    def get_split_model_parallel_rank(self):
        return torch.distributed.get_rank(group=self.split_model_parallel_group)

    def is_rank_in_split_forward(self):
        rank = torch.distributed.get_rank()
        return rank%4 == 0

    def is_rank_in_forward_and_backward0_ranks(self):
        rank = torch.distributed.get_rank()
        return rank%4 == 0 or rank%4 == 1

    def is_rank_in_split_backward0(self):
        rank = torch.distributed.get_rank()
        return rank%4 == 1

    def get_tensor_model_parallel_world_size(self):
        return torch.distributed.get_world_size(group=self.get_tensor_model_parallel_group())

    def get_data_parallel_world_size(self):
        return torch.distributed.get_world_size(group=self.data_parallel_group)

    def get_data_parallel_group(self):
        return self.data_parallel_group

    def get_data_parallel_src_rank(self):
        return self.data_parallel_global_ranks[0]

    def get_data_parallel_rank(self):
        return torch.distributed.get_rank(group=self.data_parallel_group)

    def is_rank_lm_output_master(self, backward=False):
        f = get_first_postprocess()
        if f or backward:
            return self.is_rank_in_split_backward0()
        else:
            return self.is_rank_in_split_forward()
        
    def get_embedding_group(self):
        return self.embedding_group

    def get_position_embedding_group(self):
        return self.position_embedding_group

    def is_rank_in_embedding_group(self):
        rank = torch.distributed.get_rank()
        return rank in self.embedding_global_ranks

    def is_rank_in_position_embedding_group(self):
        rank = torch.distributed.get_rank()
        return rank in self.position_embedding_global_ranks

    def get_split_parallel_mirror_group(self):
        return self.split_mirror_group

_PARALLEL_STATE = ParallelState()


#@audit-ok
# different type for split model parallel mirroring.
# can affect the communication pattern of optimizer(reduce-scatter/all-gather/all-reduce)
# A dict mapping each model parameter to a parallel mirroring type
_PARAMETER_PARALLEL_MIRRORING_TYPE_DICT = {}
import enum
class SPMirroringType(enum.Enum):
    forward_split_0 = 0
    forward_split_1 = 1
    forward_split_2 = 2
    backward = 3
    # default for non-split_model_parallel
    tensor_parallel = 4
    #default for split_model_parallel
    split_parallel_fully_shared = 5

def set_parameter_parallel_mirroring_type(param, mirroring_type=None):
    # if not using split model parallel, bypass this.
    if isinstance(mirroring_type, int):
        param.requires_grad = False
        if mirroring_type == 0:
            mirroring_type = SPMirroringType.forward_split_0
        elif mirroring_type == 1:
            mirroring_type = SPMirroringType.forward_split_1
        elif mirroring_type == 2:
            mirroring_type = SPMirroringType.forward_split_2
        else:
            assert 0, "using int({}) as mirroring type is only allowed for 0/1/2".format(mirroring_type)
    if mirroring_type == SPMirroringType.split_parallel_fully_shared:
        param.requires_grad = False
    global _PARAMETER_PARALLEL_MIRRORING_TYPE_DICT
    param_id = id(param)
    assert param_id not in _PARAMETER_PARALLEL_MIRRORING_TYPE_DICT, \
        "trying to set {} to param_id {}, but id already occupied!".format(mirroring_type, param_id)
    if mirroring_type == None:
        # set to default
        mirroring_type = SPMirroringType.split_parallel_fully_shared
    _PARAMETER_PARALLEL_MIRRORING_TYPE_DICT[param_id] = mirroring_type

def get_parameter_parallel_mirroring_type(param):
    global _PARAMETER_PARALLEL_MIRRORING_TYPE_DICT
    param_id = id(param)
    return _PARAMETER_PARALLEL_MIRRORING_TYPE_DICT.get(param_id, 
                        SPMirroringType.split_parallel_fully_shared)

def get_parameter_parallel_mirroring_type_dict():
    return _PARAMETER_PARALLEL_MIRRORING_TYPE_DICT