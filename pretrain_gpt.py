# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.

import faulthandler
faulthandler.enable()
                                                       
from asymfb.training import Trainer
from functools import partial
from asymfb import get_args, get_tokenizer
import torch
from asymfb.parallel_state import _PARALLEL_STATE as mpu
from asymfb.utils import get_attr_wrapped_model, get_ltor_masks_and_position_ids, average_losses_across_data_parallel_group
from asymfb.data.tensor_parallel import broadcast_data
forward_step_func = None

def get_batch(data_iterator):
    """Generate a batch"""
    args = get_args()
    tokenizer = get_tokenizer()

    # Items and their type.
    keys = ['text']
    datatype = torch.int64

    # Broadcast data.
    if data_iterator is not None:
        data = next(data_iterator)
    else:
        data = None
    data_b = broadcast_data(keys, data, datatype)

    # Unpack.
    tokens_ = data_b['text'].long()
    labels = tokens_[:, 1:].contiguous()
    tokens = tokens_[:, :-1].contiguous()

    # Get the masks and postition ids.
    attention_mask, loss_mask, position_ids = get_ltor_masks_and_position_ids(
        tokens,
        tokenizer.eod,
        False,
        False,
        False)

    return tokens, labels, loss_mask, attention_mask, position_ids

def loss_func(loss_mask, output_tensor):
    losses = output_tensor.float()
    loss_mask = loss_mask.view(-1).float()
    loss = torch.sum(losses.view(-1) * loss_mask) / loss_mask.sum()

    # Reduce loss for logging.
    averaged_loss = average_losses_across_data_parallel_group([loss])

    return loss, {'lm loss': averaged_loss[0]}
    

class ForwardStep:
    def __init__(self):
        self.lm_output_buffer = None
        self.timers = None
        self.tokens = None
        self.position_ids = None
        self.labels = None
        self.loss_mask = None
        self.attention_mask = None

    def __call__(self, data_iterator, model):
        """Forward step."""
        args = get_args()

        # Get the batch.
        tokens, labels, loss_mask, attention_mask, position_ids = get_batch(
            data_iterator)

        self.tokens = tokens
        self.position_ids = position_ids
        self.labels = labels
        self.loss_mask = loss_mask
        self.attention_mask = attention_mask

        output_tensor = model(tokens, position_ids, attention_mask,
                            labels=labels)

        self.output_tensor = output_tensor
        return output_tensor, partial(loss_func, loss_mask)

    def preprocess(self, data_iterator, model):
        # Get the batch.
        tokens, labels, loss_mask, attention_mask, position_ids = get_batch(
            data_iterator)
        self.attention_mask = attention_mask
        self.tokens = tokens
        self.position_ids = position_ids
        self.labels = labels
        self.loss_mask = loss_mask
        # this returned value need to be set to transformer model using model.set_input_tensor.
        pre_process_func = get_attr_wrapped_model(model, "model_pre_process")
        lm_input = pre_process_func(tokens, position_ids)
        self.lm_input = lm_input
        return lm_input

    def update_args_for_backward(self, encoder_input):
        self.attention_mask_forward.data = self.attention_mask.data
        if mpu.get_pipeline_model_parallel_rank() == 0:
            encoder_input.data = self.lm_input.data
        else:
            #@todo if is not the first stage of pipeline parallel, the input value should be set from remote.
            pass

    def main_process(self, model, attention_mask_for_pipeline=None):
        if attention_mask_for_pipeline is None:
            self.attention_mask_forward = self.attention_mask.detach()
        else:
            self.attention_mask_forward = attention_mask_for_pipeline.detach()
        #@note self.tokens, self.position_ids, self.labels are just placeholders here. can be None if nothing goes wrong.
        lm_output = model(self.tokens, self.position_ids, self.attention_mask_forward, self.labels)
        return lm_output

    def postprocess(self, model, lm_output, is_proto=False):
        if lm_output == None:
            assert self.lm_output_buffer != None, \
                "post_process need at least a proto to construct an all-reduce buffer."
            lm_output = self.lm_output_buffer
        elif is_proto and self.lm_output_buffer == None:
            self.lm_output_buffer = lm_output
        post_process_func = get_attr_wrapped_model(model, "model_post_process")
        output_tensor = post_process_func(lm_output, self.labels)
        self.output_tensor = output_tensor
        return output_tensor, partial(loss_func, self.loss_mask)
    
    def ensure_initialized(self, data_iterator):
        if self.labels is None or self.attention_mask is None:
            tokens, labels, loss_mask, attention_mask, position_ids = get_batch(
                data_iterator)
            self.attention_mask = attention_mask
            self.tokens = tokens
            self.position_ids = position_ids
            self.labels = labels
            self.loss_mask = loss_mask

forward_step = ForwardStep()

if __name__ == "__main__":

    trainer = Trainer(forward_step)
    trainer.pretrain()