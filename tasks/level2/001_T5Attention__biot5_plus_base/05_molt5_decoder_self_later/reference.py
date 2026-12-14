"""VitaKernels: T5Attention (05_molt5_decoder_self_later).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import math


import torch


import torch.nn as nn


import torch.nn.functional as F


class T5Attention(nn.Module):
    def __init__(
        self,
        d_model,
        d_kv,
        num_heads,
        is_decoder,
        has_relative_attention_bias=False,
        relative_attention_num_buckets=32,
        relative_attention_max_distance=128,
    ):
        super().__init__()
        self.is_decoder = is_decoder
        self.has_relative_attention_bias = has_relative_attention_bias
        self.relative_attention_num_buckets = relative_attention_num_buckets
        self.relative_attention_max_distance = relative_attention_max_distance
        self.num_heads = num_heads
        self.key_value_proj_dim = d_kv
        self.inner_dim = num_heads * d_kv
        self.q = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o = nn.Linear(self.inner_dim, d_model, bias=False)
        if has_relative_attention_bias:
            self.relative_attention_bias = nn.Embedding(relative_attention_num_buckets, num_heads)

    @staticmethod
    def _relative_position_bucket(relative_position, bidirectional=True, num_buckets=32, max_distance=128):
        relative_buckets = torch.zeros_like(relative_position, dtype=torch.long)
        if bidirectional:
            num_buckets //= 2
            relative_buckets += (relative_position > 0).to(torch.long) * num_buckets
            relative_position = torch.abs(relative_position)
        else:
            relative_position = -torch.minimum(relative_position, torch.zeros_like(relative_position))
        max_exact = num_buckets // 2
        is_small = relative_position < max_exact
        relative_position_if_large = max_exact + (
            torch.log(relative_position.float() / max_exact)
            / math.log(max_distance / max_exact)
            * (num_buckets - max_exact)
        ).to(torch.long)
        relative_position_if_large = torch.minimum(
            relative_position_if_large, torch.full_like(relative_position_if_large, num_buckets - 1)
        )
        relative_buckets += torch.where(is_small, relative_position, relative_position_if_large)
        return relative_buckets

    def compute_bias(self, query_length, key_length, device, dtype):
        context_position = torch.arange(query_length, dtype=torch.long, device=device)[:, None]
        memory_position = torch.arange(key_length, dtype=torch.long, device=device)[None, :]
        relative_position = memory_position - context_position
        relative_position_bucket = self._relative_position_bucket(
            relative_position,
            bidirectional=not self.is_decoder,
            num_buckets=self.relative_attention_num_buckets,
            max_distance=self.relative_attention_max_distance,
        )
        values = self.relative_attention_bias(relative_position_bucket)
        return values.permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)

    def shape(self, states):
        batch_size, seq_len, _ = states.shape
        states = states.view(batch_size, seq_len, self.num_heads, self.key_value_proj_dim)
        return states.transpose(1, 2)

    def unshape(self, states):
        batch_size, _, seq_len, _ = states.shape
        states = states.transpose(1, 2).contiguous()
        return states.view(batch_size, seq_len, self.inner_dim)

    def forward(self, hidden_states, mask=None, key_value_states=None, position_bias=None):
        batch_size, query_length, _ = hidden_states.shape
        real_seq_length = query_length
        key_states_input = hidden_states if key_value_states is None else key_value_states
        key_length = key_states_input.shape[1]
        query_states = self.shape(self.q(hidden_states))
        key_states = self.shape(self.k(key_states_input))
        value_states = self.shape(self.v(key_states_input))
        scores = torch.matmul(query_states, key_states.transpose(3, 2))
        if position_bias is None:
            if self.has_relative_attention_bias:
                position_bias = self.compute_bias(real_seq_length, key_length, scores.device, scores.dtype)
            else:
                position_bias = torch.zeros(
                    (1, self.num_heads, real_seq_length, key_length), device=scores.device, dtype=scores.dtype
                )
            if mask is not None:
                position_bias = position_bias + mask
        scores = scores + position_bias
        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(scores.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        return self.o(self.unshape(attn_output)), position_bias


class Model(T5Attention):
    def __init__(self, d_model, d_kv, num_heads, is_decoder, has_relative_attention_bias, relative_attention_num_buckets, relative_attention_max_distance):
        super().__init__(d_model=d_model, d_kv=d_kv, num_heads=num_heads, is_decoder=is_decoder, has_relative_attention_bias=has_relative_attention_bias, relative_attention_num_buckets=relative_attention_num_buckets, relative_attention_max_distance=relative_attention_max_distance)
    def forward(self, hidden_states, mask=None, key_value_states=None, position_bias=None):
        return super().forward(
            hidden_states,
            mask=mask,
            key_value_states=key_value_states,
            position_bias=position_bias,
        )


def get_init_inputs():
    return [512, 64, 8, True, False, 32, 128]


def get_inputs():
    """MolT5 decoder self-attention with reused position bias."""
    length = 64
    positions = torch.arange(length)
    allowed = positions[None, :] <= positions[:, None]
    causal_mask = torch.zeros(length, length).masked_fill(~allowed, -1e9)
    position_bias = causal_mask[None, None] + 0.02 * torch.randn(1, 8, length, length)
    return [torch.randn(1, length, 512), causal_mask[None, None], None, position_bias]
