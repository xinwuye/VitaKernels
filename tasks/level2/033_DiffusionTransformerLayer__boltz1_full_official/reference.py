"""VitaKernels: DiffusionTransformerLayer (boltz1_full_official).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""
# Portions copyright (c) 2024 Phil Wang (alphafold3-pytorch, MIT).

import torch
from einops.layers.torch import Rearrange
from torch import Tensor, nn
from functools import partial
import torch.nn.functional as F
from torch.nn import Linear, Module
from torch import nn, sigmoid
from torch.nn import LayerNorm, Linear, Module, Sequential


def _l2_initialize_cd37_final_init_(weights):
    with torch.no_grad():
        weights.fill_(0.0)


class _l2_attention_098b_AttentionPairBias(nn.Module):
    """Attention pair bias layer."""

    def __init__(
        self,
        c_s: int,
        c_z: int,
        num_heads: int,
        inf: float = 1000000.0,
        initial_norm: bool = True,
    ) -> None:
        """Initialize the attention pair bias layer.

        Parameters
        ----------
        c_s : int
            The input sequence dimension.
        c_z : int
            The input pairwise dimension.
        num_heads : int
            The number of heads.
        inf : float, optional
            The inf value, by default 1e6
        initial_norm: bool, optional
            Whether to apply layer norm to the input, by default True

        """
        super().__init__()
        assert c_s % num_heads == 0
        self.c_s = c_s
        self.num_heads = num_heads
        self.head_dim = c_s // num_heads
        self.inf = inf
        self.initial_norm = initial_norm
        if self.initial_norm:
            self.norm_s = nn.LayerNorm(c_s)
        self.proj_q = nn.Linear(c_s, c_s)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)
        self.proj_z = nn.Sequential(
            nn.LayerNorm(c_z),
            nn.Linear(c_z, num_heads, bias=False),
            Rearrange("b ... h -> b h ..."),
        )
        self.proj_o = nn.Linear(c_s, c_s, bias=False)
        _l2_initialize_cd37_final_init_(self.proj_o.weight)

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        multiplicity: int = 1,
        to_keys=None,
        model_cache=None,
    ) -> Tensor:
        """Forward pass.

        Parameters
        ----------
        s : torch.Tensor
            The input sequence tensor (B, S, D)
        z : torch.Tensor
            The input pairwise tensor (B, N, N, D)
        mask : torch.Tensor
            The pairwise mask tensor (B, N)
        multiplicity : int, optional
            The diffusion batch size, by default 1

        Returns
        -------
        torch.Tensor
            The output sequence tensor.

        """
        B = s.shape[0]
        if self.initial_norm:
            s = self.norm_s(s)
        if to_keys is not None:
            k_in = to_keys(s)
            mask = to_keys(mask.unsqueeze(-1)).squeeze(-1)
        else:
            k_in = s
        q = self.proj_q(s).view(B, -1, self.num_heads, self.head_dim)
        k = self.proj_k(k_in).view(B, -1, self.num_heads, self.head_dim)
        v = self.proj_v(k_in).view(B, -1, self.num_heads, self.head_dim)
        if model_cache is None or "z" not in model_cache:
            z = self.proj_z(z)
            if model_cache is not None:
                model_cache["z"] = z
        else:
            z = model_cache["z"]
        z = z.repeat_interleave(multiplicity, 0)
        g = self.proj_g(s).sigmoid()
        with torch.autocast("cuda", enabled=False):
            attn = torch.einsum("bihd,bjhd->bhij", q.float(), k.float())
            attn = attn / self.head_dim**0.5 + z.float()
            attn = attn + (1 - mask[:, None, None].float()) * -self.inf
            attn = attn.softmax(dim=-1)
            o = torch.einsum("bhij,bjhd->bihd", attn, v.float()).to(v.dtype)
        o = o.reshape(B, -1, self.c_s)
        o = self.proj_o(g * o)
        return o


_l2_utils_1d23_LinearNoBias = partial(Linear, bias=False)


def _l2_utils_1d23_exists(v):
    return v is not None


def _l2_utils_1d23_default(v, d):
    return v if _l2_utils_1d23_exists(v) else d


class _l2_utils_1d23_SwiGLU(Module):

    def forward(self, x):
        (x, gates) = x.chunk(2, dim=-1)
        return F.silu(gates) * x


class _l2_transformers_171e_AdaLN(Module):
    """Adaptive Layer Normalization"""

    def __init__(self, dim, dim_single_cond):
        """Initialize the adaptive layer normalization.

        Parameters
        ----------
        dim : int
            The input dimension.
        dim_single_cond : int
            The single condition dimension.

        """
        super().__init__()
        self.a_norm = LayerNorm(dim, elementwise_affine=False, bias=False)
        self.s_norm = LayerNorm(dim_single_cond, bias=False)
        self.s_scale = Linear(dim_single_cond, dim)
        self.s_bias = _l2_utils_1d23_LinearNoBias(dim_single_cond, dim)

    def forward(self, a, s):
        a = self.a_norm(a)
        s = self.s_norm(s)
        a = sigmoid(self.s_scale(s)) * a + self.s_bias(s)
        return a


class _l2_transformers_171e_ConditionedTransitionBlock(Module):
    """Conditioned Transition Block"""

    def __init__(self, dim_single, dim_single_cond, expansion_factor=2):
        """Initialize the conditioned transition block.

        Parameters
        ----------
        dim_single : int
            The single dimension.
        dim_single_cond : int
            The single condition dimension.
        expansion_factor : int, optional
            The expansion factor, by default 2

        """
        super().__init__()
        self.adaln = _l2_transformers_171e_AdaLN(dim_single, dim_single_cond)
        dim_inner = int(dim_single * expansion_factor)
        self.swish_gate = Sequential(
            _l2_utils_1d23_LinearNoBias(dim_single, dim_inner * 2),
            _l2_utils_1d23_SwiGLU(),
        )
        self.a_to_b = _l2_utils_1d23_LinearNoBias(dim_single, dim_inner)
        self.b_to_a = _l2_utils_1d23_LinearNoBias(dim_inner, dim_single)
        output_projection_linear = Linear(dim_single_cond, dim_single)
        nn.init.zeros_(output_projection_linear.weight)
        nn.init.constant_(output_projection_linear.bias, -2.0)
        self.output_projection = nn.Sequential(output_projection_linear, nn.Sigmoid())

    def forward(self, a, s):
        a = self.adaln(a, s)
        b = self.swish_gate(a) * self.a_to_b(a)
        a = self.output_projection(s) * self.b_to_a(b)
        return a


class _l2_transformers_171e_DiffusionTransformerLayer(Module):
    """Diffusion Transformer Layer"""

    def __init__(self, heads, dim=384, dim_single_cond=None, dim_pairwise=128):
        """Initialize the diffusion transformer layer.

        Parameters
        ----------
        heads : int
            The number of heads.
        dim : int, optional
            The dimension, by default 384
        dim_single_cond : int, optional
            The single condition dimension, by default None
        dim_pairwise : int, optional
            The pairwise dimension, by default 128

        """
        super().__init__()
        dim_single_cond = _l2_utils_1d23_default(dim_single_cond, dim)
        self.adaln = _l2_transformers_171e_AdaLN(dim, dim_single_cond)
        self.pair_bias_attn = _l2_attention_098b_AttentionPairBias(
            c_s=dim, c_z=dim_pairwise, num_heads=heads, initial_norm=False
        )
        self.output_projection_linear = Linear(dim_single_cond, dim)
        nn.init.zeros_(self.output_projection_linear.weight)
        nn.init.constant_(self.output_projection_linear.bias, -2.0)
        self.output_projection = nn.Sequential(
            self.output_projection_linear, nn.Sigmoid()
        )
        self.transition = _l2_transformers_171e_ConditionedTransitionBlock(
            dim_single=dim, dim_single_cond=dim_single_cond
        )

    def forward(
        self, a, s, z, mask=None, to_keys=None, multiplicity=1, layer_cache=None
    ):
        b = self.adaln(a, s)
        b = self.pair_bias_attn(
            s=b,
            z=z,
            mask=mask,
            multiplicity=multiplicity,
            to_keys=to_keys,
            model_cache=layer_cache,
        )
        b = self.output_projection(s) * b
        a = a + b
        a = a + self.transition(a, s)
        return a


DiffusionTransformerLayer = _l2_transformers_171e_DiffusionTransformerLayer


class Model(DiffusionTransformerLayer):
    def __init__(self, heads, dim, dim_single_cond, dim_pairwise):
        super().__init__(
            heads=heads,
            dim=dim,
            dim_single_cond=dim_single_cond,
            dim_pairwise=dim_pairwise,
        )
        # Public nondegenerate projections; the original gate biases remain -2.
        nn.init.xavier_uniform_(self.pair_bias_attn.proj_o.weight)
        nn.init.xavier_uniform_(self.output_projection_linear.weight)
        nn.init.xavier_uniform_(self.transition.output_projection[0].weight)


def get_init_inputs():
    return [16, 768, 768, 128]


def get_inputs():
    tokens = 8
    return [
        torch.randn(1, tokens, 768),
        torch.randn(1, tokens, 768),
        torch.randn(1, tokens, tokens, 128),
        torch.ones(1, tokens, dtype=torch.bool),
    ]
