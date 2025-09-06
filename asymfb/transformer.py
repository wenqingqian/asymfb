# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
import torch
import math
from .module import MegatronModule
from .tp_layer import (
    ColumnParallelLinear,
    RowChunkedLinear,
    RowParallelLinear
)
from .utils import split_tensor_along_last_dim, divide, make_viewless_tensor, attention_mask_func
import torch.nn.functional as F
from typing import Optional
from asymfb import get_args, get_global_mem_buffer
from .parallel_state import _PARALLEL_STATE as mpu
from .fused_kernel.fused_layer_norm import MixedFusedLayerNorm as LayerNorm
from .fused_kernel.fused_softmax import FusedScaleMaskSoftmax
from .fused_kernel.fused_bias_gelu import bias_gelu_impl
from contextlib import nullcontext
from .rope import apply_rotary_pos_emb
from .checkpoint import checkpoint


AttnMaskType_padding = 1
class DropPath(MegatronModule):

    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, hidden_state):
        if self.drop_prob == 0. or not self.training:
            return hidden_state
        keep_prob = 1 - self.drop_prob
        # work with diff dim tensors, not just 2D ConvNets
        # hidden_state: [s, b, h]
        shape = (1,) + (hidden_state.shape[1],) + (1,) * (hidden_state.ndim - 2)
        random_tensor = keep_prob + \
            torch.rand(shape, dtype=hidden_state.dtype, device=hidden_state.device)
        random_tensor.floor_()  # binarize
        output = hidden_state.div(keep_prob) * random_tensor
        return output


class ChunkedMLP(MegatronModule):

    def __init__(self, init_method, output_layer_init_method, layer_number):
        super(ChunkedMLP, self).__init__()
        args = get_args()
        self.layer_number = layer_number

        self.chunk_num = 3

        self.dense_h_to_4h = torch.nn.ModuleList()
        for chunk_id in range(self.chunk_num):
            self.dense_h_to_4h.append(ColumnParallelLinear(
                args.hidden_size,
                args.ffn_hidden_size,
                gather_output=False,
                init_method=init_method,
                skip_bias_add=True,
                params_dtype=args.params_dtype))

        # Project back to h.
        self.dense_4h_to_h = RowChunkedLinear(
            args.ffn_hidden_size,
            args.hidden_size,
            input_is_parallel=True,
            init_method=output_layer_init_method,
            skip_bias_add=True,
            params_dtype=args.params_dtype)

    def forward(self, hidden_states):
        intermediate_parallel_list = []
        for chunk_id in range(self.chunk_num):
            # [s, b, 4hp]
            intermediate_parallel, bias_parallel = self.dense_h_to_4h[chunk_id](hidden_states)
            intermediate_parallel_list.append( bias_gelu_impl(intermediate_parallel, bias_parallel) )

        # [s, b, h]
        output, output_bias = self.dense_4h_to_h(intermediate_parallel_list)
        return output, output_bias

class ParallelMLP(MegatronModule):

    def __init__(self, init_method, output_layer_init_method, layer_number):
        super(ParallelMLP, self).__init__()
        args = get_args()

        self.layer_number = layer_number

        self.dense_h_to_4h = ColumnParallelLinear(
            args.hidden_size,
            args.ffn_hidden_size,
            gather_output=False,
            init_method=init_method,
            skip_bias_add=True,
            params_dtype=args.params_dtype)

        # Project back to h.
        self.dense_4h_to_h = RowParallelLinear(
            args.ffn_hidden_size,
            args.hidden_size,
            input_is_parallel=True,
            init_method=output_layer_init_method,
            skip_bias_add=True,
            params_dtype=args.params_dtype)

    def forward(self, hidden_states):

        # [s, b, 4hp]
        intermediate_parallel, bias_parallel = self.dense_h_to_4h(hidden_states)

        intermediate_parallel = bias_gelu_impl(intermediate_parallel, bias_parallel)
        # [s, b, h]
        output, output_bias = self.dense_4h_to_h(intermediate_parallel)

        return output, output_bias

class CoreAttention(MegatronModule):

    def __init__(self, layer_number,
                 attn_mask_type=AttnMaskType_padding, split_parallel_chunked=False):
        super(CoreAttention, self).__init__()
        args = get_args()
        
        self.fp16 = True
        self.bf16 = False
        self.apply_query_key_layer_scaling = True
        self.attention_softmax_in_fp32 = False
        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True
        self.layer_number = max(1, layer_number)
        self.attn_mask_type = attn_mask_type

        projection_size = args.hidden_size

        # Per attention head and per partition values.
        world_size = 3
        self.hidden_size_per_partition = divide(projection_size, world_size)
        self.hidden_size_per_attention_head = divide(
            projection_size, args.num_attention_heads)
        self.num_attention_heads_per_partition = divide(
            args.num_attention_heads, world_size)

        coeff = None
        self.norm_factor = math.sqrt(self.hidden_size_per_attention_head)
        if self.apply_query_key_layer_scaling:
            coeff = self.layer_number
            self.norm_factor *= coeff

        
        self.scale_mask_softmax = FusedScaleMaskSoftmax(
            self.fp16, self.bf16,
            self.attn_mask_type,
            False,
            attention_mask_func,
            self.attention_softmax_in_fp32,
            coeff)

        # Dropout. Note that for a single iteration, this layer will generate
        # different outputs on different number of parallel partitions but
        # on average it should not be partition dependent.
        self.attention_dropout = torch.nn.Dropout(args.attention_dropout)

    def forward(self, query_layer, key_layer,
                value_layer, attention_mask, tracker_id=None):

        # ===================================
        # Raw attention scores. [b, np, s, s]
        # ===================================

        # [b, np, sq, sk]
        output_size = (query_layer.size(1),
                       query_layer.size(2),
                       query_layer.size(0),
                       key_layer.size(0))

        # [sq, b, np, hn] -> [sq, b * np, hn]
        query_layer = query_layer.reshape(output_size[2],
                                       output_size[0] * output_size[1], -1)
        # [sk, b, np, hn] -> [sk, b * np, hn]
        key_layer = key_layer.reshape(output_size[3],
                                   output_size[0] * output_size[1], -1)

        # preallocting input tensor: [b * np, sq, sk]
        matmul_input_buffer = get_global_mem_buffer().get_tensor(
            (output_size[0]*output_size[1], output_size[2], output_size[3]),
            query_layer.dtype, "mpu")

        # Raw attention scores. [b * np, sq, sk]
        matmul_result = torch.baddbmm(
            matmul_input_buffer,
            query_layer.transpose(0, 1),   # [b * np, sq, hn]
            key_layer.transpose(0, 1).transpose(1, 2),  # [b * np, hn, sk]
            beta=0.0, alpha=(1.0/self.norm_factor))

        # change view to [b, np, sq, sk]
        attention_scores = matmul_result.view(*output_size)

        # ===========================
        # Attention probs and dropout
        # ===========================

        # attention scores and attention mask [b, np, sq, sk]
        attention_probs = self.scale_mask_softmax(attention_scores,
                                                  attention_mask)

        attention_probs = self.attention_dropout(attention_probs)

        # =========================
        # Context layer. [sq, b, hp]
        # =========================

        # value_layer -> context layer.
        # [sk, b, np, hn] --> [b, np, sq, hn]

        # context layer shape: [b, np, sq, hn]
        output_size = (value_layer.size(1),
                       value_layer.size(2),
                       query_layer.size(0),
                       value_layer.size(3))

        # change view [sk, b * np, hn]
        value_layer = value_layer.reshape(value_layer.size(0),
                                       output_size[0] * output_size[1], -1)

        # change view [b * np, sq, sk]
        attention_probs = attention_probs.view(output_size[0] * output_size[1],
                                               output_size[2], -1)

        # matmul: [b * np, sq, hn]
        context_layer = torch.bmm(attention_probs, value_layer.transpose(0, 1))

        # change view [b, np, sq, hn]
        context_layer = context_layer.view(*output_size)

        # [b, np, sq, hn] --> [sq, b, np, hn]
        context_layer = context_layer.permute(2, 0, 1, 3).contiguous()

        # [sq, b, np, hn] --> [sq, b, hp]
        new_context_layer_shape = context_layer.size()[:-2] + \
            (self.hidden_size_per_partition,)
        context_layer = context_layer.view(*new_context_layer_shape)

        return context_layer

class ChunkedAttention(MegatronModule):
    """Chunked self-attention layer abstract class.

    Self-attention layer takes input with size [s, b, h]
    and returns output of the same size.
    """

    def __init__(self, init_method,
                 output_layer_init_method, layer_number,
                 attn_mask_type=AttnMaskType_padding):
        super(ChunkedAttention, self).__init__()
        args = get_args()
        self.layer_number = max(1, layer_number)
        self.attn_mask_type = attn_mask_type
        self.params_dtype = args.params_dtype

        projection_size = args.hidden_size

        # Per attention head and per partition values.
        world_size = 3
        self.chunk_num = world_size
        self.hidden_size_per_attention_head = divide(
            projection_size, args.num_attention_heads)
        self.num_attention_heads_per_partition = divide(
            args.num_attention_heads, world_size)

        self.query_key_value = torch.nn.ModuleList()
        for chunk_id in range(world_size):

            self.query_key_value.append( ColumnParallelLinear(
                args.hidden_size,
                3 * projection_size,
                gather_output=False,
                init_method=init_method,
                params_dtype=args.params_dtype) )

        self.core_attention = CoreAttention(self.layer_number,
                                            self.attn_mask_type, split_parallel_chunked=True)

        # Output.
        self.dense = RowChunkedLinear(
            projection_size,
            args.hidden_size,
            input_is_parallel=True,
            init_method=output_layer_init_method,
            skip_bias_add=True,
            chunk_num=world_size,
            params_dtype=args.params_dtype)

    def forward(self, hidden_states, attention_mask,
                rotary_pos_emb=None):
        # =====================
        # Query, Key, and Value
        # =====================
        context_layer_chunks = []
        for chunk_id in range(self.chunk_num):
            # Attention heads [sq, b, h] --> [sq, b, (np * 3 * hn)]
            mixed_x_layer, _ = self.query_key_value[chunk_id](hidden_states)
            query_layer, key_layer, value_layer = split_tensor_along_last_dim(mixed_x_layer, 3)

            # Changed layout, for compatibility with CKPT conversion
            new_tensor_shape = query_layer.size()[:-1] + \
                (self.num_attention_heads_per_partition, self.hidden_size_per_attention_head)
            
            query_layer = query_layer.view(new_tensor_shape)
            key_layer = key_layer.view(new_tensor_shape)
            value_layer = value_layer.view(new_tensor_shape)

            # duplicate the pos_emb for self attention
            if rotary_pos_emb is not None:
                if isinstance(rotary_pos_emb, tuple):
                    rotary_pos_emb = rotary_pos_emb
                else:
                    rotary_pos_emb = ((rotary_pos_emb,) * 2)

            # ==================================
            # core attention computation
            # ==================================

            # apply relative positional encoding (rotary embedding)
            if rotary_pos_emb is not None:
                q_pos_emb, k_pos_emb = rotary_pos_emb
                query_layer = apply_rotary_pos_emb(query_layer, q_pos_emb)
                key_layer = apply_rotary_pos_emb(key_layer, k_pos_emb)
                # TODO, can apply positional embedding to value_layer so it has
                # absolute positional embedding.
                # otherwise, only relative positional embedding takes effect
                # value_layer = apply_rotary_pos_emb(value_layer, k_pos_emb)


            context_layer = self.core_attention(
                query_layer, key_layer, value_layer, attention_mask, tracker_id=chunk_id)

            context_layer_chunks.append(context_layer)

        # =================
        # Output. [sq, b, h]
        # =================

        output, bias = self.dense(context_layer_chunks)

        return output, bias


class ParallelAttention(MegatronModule):
    """Parallel self-attention layer abstract class.

    Self-attention layer takes input with size [s, b, h]
    and returns output of the same size.
    """

    def __init__(self, init_method,
                 output_layer_init_method, layer_number,
                 attn_mask_type=AttnMaskType_padding):
        super(ParallelAttention, self).__init__()
        args = get_args()
        self.layer_number = max(1, layer_number)
        self.attn_mask_type = attn_mask_type
        self.params_dtype = args.params_dtype

        projection_size = args.hidden_size

        # Per attention head and per partition values.
        world_size = 3
        self.hidden_size_per_attention_head = divide(
            projection_size, args.num_attention_heads)
        self.num_attention_heads_per_partition = divide(
            args.num_attention_heads, world_size)

        # Strided linear layer.
        self.query_key_value = ColumnParallelLinear(
            args.hidden_size,
            3 * projection_size,
            gather_output=False,
            init_method=init_method,
            params_dtype=args.params_dtype)

        self.core_attention = CoreAttention(self.layer_number,
                                            self.attn_mask_type)

        # Output.
        self.dense = RowParallelLinear(
            projection_size,
            args.hidden_size,
            input_is_parallel=True,
            init_method=output_layer_init_method,
            skip_bias_add=True,
            params_dtype=args.params_dtype)

    def forward(self, hidden_states, attention_mask,
                encoder_output=None, rotary_pos_emb=None):
        # hidden_states: [sq, b, h]

        # =====================
        # Query, Key, and Value
        # =====================

        # Attention heads [sq, b, h] --> [sq, b, (np * 3 * hn)]
        mixed_x_layer, _ = self.query_key_value(hidden_states)
        query_layer, key_layer, value_layer = split_tensor_along_last_dim(mixed_x_layer, 3)

        # Changed layout, for compatibility with CKPT conversion
        new_tensor_shape = query_layer.size()[:-1] + \
            (self.num_attention_heads_per_partition, self.hidden_size_per_attention_head)
        
        query_layer = query_layer.view(new_tensor_shape)
        key_layer = key_layer.view(new_tensor_shape)
        value_layer = value_layer.view(new_tensor_shape)

        # duplicate the pos_emb for self attention
        if rotary_pos_emb is not None:
            if isinstance(rotary_pos_emb, tuple):
                rotary_pos_emb = rotary_pos_emb
            else:
                rotary_pos_emb = ((rotary_pos_emb,) * 2)

        # ==================================
        # core attention computation
        # ==================================
        # apply relative positional encoding (rotary embedding)
        if rotary_pos_emb is not None:
            q_pos_emb, k_pos_emb = rotary_pos_emb
            query_layer = apply_rotary_pos_emb(query_layer, q_pos_emb)
            key_layer = apply_rotary_pos_emb(key_layer, k_pos_emb)

        context_layer = self.core_attention(
            query_layer, key_layer, value_layer, attention_mask)

        # =================
        # Output. [sq, b, h]
        # =================
        output, bias = self.dense(context_layer)

        return output, bias


def bias_dropout_add(x: torch.Tensor, bias: Optional[torch.Tensor], residual: torch.Tensor, prob: float, training: bool):
    if bias is not None:
        x = x + bias
    out = torch.nn.functional.dropout(x, p=prob, training=training)
    out = residual + out
    return out


def get_bias_dropout_add(training):
    def _bias_dropout_add(x, bias, residual, prob, do_split):
        return bias_dropout_add(x, bias, residual, prob, training, do_split)
    return _bias_dropout_add


@torch.jit.script
def bias_dropout_add_fused_train(x: torch.Tensor,
                                 bias: Optional[torch.Tensor],
                                 residual: torch.Tensor,
                                 prob: float) -> torch.Tensor:
    return bias_dropout_add(x, bias, residual, prob, True)


class ParallelTransformerLayer(MegatronModule):
    """A single transformer layer.

    Transformer layer takes input with size [s, b, h] and returns an
    output of the same size.
    """

    def __init__(self, init_method, output_layer_init_method,
                 layer_number,
                 self_attn_mask_type=AttnMaskType_padding,
                 drop_path_rate=0., fuse_final_layernorm=False):
        args = get_args()

        super(ParallelTransformerLayer, self).__init__()
        self.layer_number = layer_number

        self.apply_residual_connection_post_layernorm = False

        self.fp32_residual_connection = False

        self.fuse_final_layernorm = fuse_final_layernorm
        
        self.split_parallel_forward = mpu.is_rank_in_split_forward()
        
        # Layernorm on the input data.
        self.input_layernorm = LayerNorm(
            args.hidden_size,
            eps=1e-5,
            no_persist_layer_norm=False,
            sequence_parallel=False,
            apply_layernorm_1p=False)

        # Self attention.
        if not self.split_parallel_forward:
            self.self_attention = ParallelAttention(
                init_method,
                output_layer_init_method,
                layer_number,
                attn_mask_type=self_attn_mask_type)
        else:
            self.self_attention = ChunkedAttention(
                init_method,
                output_layer_init_method,
                layer_number,
                attn_mask_type=self_attn_mask_type)
        self.hidden_dropout = args.hidden_dropout
        self.bias_dropout_fusion = True
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else None

        # Layernorm on the attention output
        self.post_attention_layernorm = LayerNorm(
            args.hidden_size,
            eps=1e-5,
            no_persist_layer_norm=False,
            sequence_parallel=False,
            apply_layernorm_1p=False)


        if not self.split_parallel_forward:
            self.mlp = ParallelMLP(init_method, output_layer_init_method, layer_number)
        else:
            self.mlp = ChunkedMLP(init_method, output_layer_init_method, layer_number)

        if self.fuse_final_layernorm:
            self.final_layernorm = LayerNorm(
                args.hidden_size,
                eps=1e-5,
                no_persist_layer_norm=False,
                sequence_parallel=False,
                apply_layernorm_1p=False)

        # Set bias+dropout+add fusion grad_enable execution handler.
        TORCH_MAJOR = int(torch.__version__.split('.')[0])
        TORCH_MINOR = int(torch.__version__.split('.')[1])
        use_nvfuser = TORCH_MAJOR > 1 or (TORCH_MAJOR == 1 and TORCH_MINOR >= 10)
        self.bias_dropout_add_exec_handler = \
                nullcontext if use_nvfuser else torch.enable_grad

    def forward(self, hidden_states, attention_mask,
                encoder_output=None, enc_dec_attn_mask=None, rotary_pos_emb=None):
        # hidden_states: [s, b, h]

        # Layer norm at the beginning of the transformer layer.
        layernorm_output = self.input_layernorm(hidden_states)
        # Self attention.
        attention_output, attention_bias = \
            self.self_attention(
                layernorm_output,
                attention_mask,
                rotary_pos_emb=rotary_pos_emb)

        # Residual connection.
        if self.apply_residual_connection_post_layernorm:
            residual = layernorm_output
        else:
            residual = hidden_states

        if self.drop_path is None:
            # jit scripting for a nn.module (with dropout) is not
            # trigerring the fusion kernel. For now, we use two
            # different nn.functional routines to account for varying
            # dropout semantics during training and inference phases.
            if self.bias_dropout_fusion:
                if self.training:
                    bias_dropout_add_func = bias_dropout_add_fused_train
                else:
                    assert 0
            else:
                bias_dropout_add_func = get_bias_dropout_add(self.training)

            if attention_bias is not None:
                attention_bias = attention_bias.expand_as(attention_output)
            with self.bias_dropout_add_exec_handler():
                layernorm_input = bias_dropout_add_func(
                    attention_output,
                    attention_bias,
                    residual,
                    self.hidden_dropout)

        # Layer norm post the self attention.
        layernorm_output = self.post_attention_layernorm(layernorm_input)

        # MLP.
        mlp_output, mlp_bias = self.mlp(layernorm_output)

        # Second residual connection.
        if self.apply_residual_connection_post_layernorm:
            residual = layernorm_output
        else:
            residual = layernorm_input

        if self.drop_path is None:
            if mlp_bias is not None:
                mlp_bias = mlp_bias.expand_as(mlp_output)
            with self.bias_dropout_add_exec_handler():
                output = bias_dropout_add_func(
                    mlp_output,
                    mlp_bias,
                    residual,
                    self.hidden_dropout)

            output = make_viewless_tensor(inp = output,
                                                     requires_grad = output.requires_grad,
                                                     keep_graph = True)

        if self.fuse_final_layernorm:
            output = self.final_layernorm(output)

        return output


class ParallelTransformer(MegatronModule):
    """Transformer class."""

    def __init__(self, init_method, output_layer_init_method,
                 self_attn_mask_type=AttnMaskType_padding,
                 post_layer_norm=True,
                 pre_process=True, post_process=True,
                 drop_path_rate=0.0, fuse_final_layernorm=False):
        super(ParallelTransformer, self).__init__()
        args = get_args()

        self.post_layer_norm = post_layer_norm
        self.pre_process = pre_process
        self.post_process = post_process
        self.input_tensor = None
        self.drop_path_rate = drop_path_rate
        self.fuse_final_layernorm = fuse_final_layernorm

        # Number of layers.
        self.num_layers = args.num_layers // args.pipeline_model_parallel_size

        self.drop_path_rates = [rate.item() for rate in torch.linspace(0, self.drop_path_rate, args.num_layers)]

        # Transformer layers.
        def build_layer(layer_number):
            if self.fuse_final_layernorm and self.post_process \
                and layer_number == mpu.get_pipeline_model_parallel_world_size() * self.num_layers:
                return ParallelTransformerLayer(
                    init_method,
                    output_layer_init_method,
                    layer_number,
                    self_attn_mask_type=self_attn_mask_type,
                    drop_path_rate=self.drop_path_rates[layer_number - 1],
                    fuse_final_layernorm=True
                )
            else:
                return ParallelTransformerLayer(
                    init_method,
                    output_layer_init_method,
                    layer_number,
                    self_attn_mask_type=self_attn_mask_type,
                    drop_path_rate=self.drop_path_rates[layer_number - 1])

        offset = mpu.get_pipeline_model_parallel_rank() * self.num_layers

        self.layers = torch.nn.ModuleList(
            [build_layer(i + 1 + offset) for i in range(self.num_layers)])

        if self.post_process and self.post_layer_norm and not self.fuse_final_layernorm:
            # Final layer norm before output.
            self.final_layernorm = LayerNorm(
                args.hidden_size,
                eps=1e-5,
                no_persist_layer_norm=False,
                sequence_parallel=False,
                apply_layernorm_1p=False)

    def _get_layer(self, layer_number):
        return self.layers[layer_number]

    def _checkpointed_forward(self, hidden_states, attention_mask,
                              encoder_output, enc_dec_attn_mask,
                              rotary_pos_emb):
        """Forward method with activation checkpointing."""
        def custom(start, end):
            def custom_forward(*args, **kwargs):
                x_, *args = args
                for index in range(start, end):
                    layer = self._get_layer(index)
                    x_ = layer(x_, *args, **kwargs)
                return x_

            return custom_forward

        l = 0
        while l < self.num_layers:
            hidden_states = checkpoint(
                custom(l, l + 1),
                hidden_states, attention_mask, encoder_output,
                enc_dec_attn_mask, rotary_pos_emb)

            l += 1

        return hidden_states

    def set_input_tensor(self, input_tensor):
        self.input_tensor = input_tensor

    def forward(self, hidden_states, attention_mask,
                encoder_output=None, enc_dec_attn_mask=None,
                rotary_pos_emb=None):

        # hidden_states: [s, b, h]
        # Checks.
        if not self.pre_process:
            # See set_input_tensor()
            hidden_states = self.input_tensor

        hidden_states = make_viewless_tensor(
            hidden_states,
            requires_grad=True,
            keep_graph=True,
        )

        # Forward pass.
        hidden_states = self._checkpointed_forward(hidden_states,
                                                    attention_mask,
                                                    encoder_output,
                                                    enc_dec_attn_mask,
                                                    rotary_pos_emb)

        # Final layer norm.
        if self.post_process and self.post_layer_norm and not self.fuse_final_layernorm:
            hidden_states = self.final_layernorm(hidden_states)

        return hidden_states
