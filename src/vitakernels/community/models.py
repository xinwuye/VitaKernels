"""Thin interface/state adapters around unchanged, pinned native computations."""

from __future__ import annotations

import ast
from functools import lru_cache, partial
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import sys
import types
import warnings

import torch
from torch import nn, einsum
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange

from .catalog import ROOT


def verify_source(relative):
    lock = json.loads((ROOT / "sources.lock.json").read_text())
    record = next(r for r in lock["sources"] if r["path"] == relative)
    path = ROOT / "upstream" / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Native source digest mismatch: {relative}")
    return path


def _module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _definitions(relative, names, extra=None):
    """Load exact upstream definitions, excluding unrelated model/data imports."""
    path = verify_source(relative)
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError(f"Incomplete native definition closure: {relative}")
    name = "vitakernels_community_" + relative.replace("/", "_").replace(".", "_")
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__dict__.update({
        "torch": torch, "nn": nn, "F": F, "math": math,
        "einsum": einsum, "rearrange": rearrange, "reduce": reduce,
        "repeat": repeat, "Rearrange": Rearrange, "partial": partial,
        "warnings": warnings,
    })
    module.__dict__.update(extra or {})
    sys.modules[name] = module
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), module.__dict__)
    return module


def _require_version(package, version):
    actual = importlib.metadata.version(package)
    if actual != version:
        raise RuntimeError(f"Expected {package}=={version}, got {actual}")


@lru_cache(maxsize=1)
def _mamba_class():
    _require_version("mamba-ssm", "1.2.0.post1")
    _require_version("causal-conv1d", "1.2.0.post2")
    # Avoid importing unrelated language-model generation dependencies. Native
    # Mamba modules, Triton operations and compiled CUDA extensions are unchanged.
    base = Path(importlib.metadata.distribution("mamba-ssm").locate_file("mamba_ssm"))
    for name, directory in (
        ("mamba_ssm", base), ("mamba_ssm.modules", base / "modules"),
        ("mamba_ssm.ops", base / "ops"), ("mamba_ssm.ops.triton", base / "ops/triton"),
    ):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(directory)]
            sys.modules[name] = module
    expected = verify_source("mamba/mamba_simple.py").read_bytes()
    installed = base / "modules/mamba_simple.py"
    if installed.read_bytes() != expected:
        raise ValueError("Installed native Mamba does not match the frozen upstream source")
    interface = base / "ops/selective_scan_interface.py"
    if interface.read_bytes() != verify_source("mamba/selective_scan_interface.py").read_bytes():
        raise ValueError("Installed selective-scan interface differs from its source pin")
    return importlib.import_module("mamba_ssm.modules.mamba_simple").Mamba


@lru_cache(maxsize=1)
def _hyena_class():
    module = _definitions("hyenadna/standalone_hyenadna.py", {
        "fftconv", "OptimModule", "Sin", "PositionalEmbedding",
        "ExponentialModulation", "HyenaFilter", "HyenaOperator",
    })
    return module.HyenaOperator


@lru_cache(maxsize=1)
def _enformer_classes():
    return _definitions("enformer/modeling_enformer.py", {
        "exists", "default", "get_positional_features_exponential",
        "get_positional_features_central_mask", "gamma_pdf",
        "get_positional_features_gamma", "get_positional_embed",
        "relative_shift", "Attention", "AttentionPool",
    })


@lru_cache(maxsize=1)
def _dnabert_class():
    padding = _module_from_file("vitakernels_dnabert_padding", verify_source("dnabert2/bert_padding.py"))
    # Preserve upstream's own ImportError fallback; do not disable a successfully
    # imported native Triton path or change its internal dtype decisions.
    try:
        flash = _module_from_file("vitakernels_dnabert_flash", verify_source("dnabert2/flash_attn_triton.py"))
        flash_fn = flash.flash_attn_qkvpacked_func
    except ImportError:
        flash_fn = None
    module = _definitions("dnabert2/bert_layers.py", {"BertUnpadSelfAttention"}, {
        "pad_input": padding.pad_input, "unpad_input_only": padding.unpad_input_only,
        "flash_attn_qkvpacked_func": flash_fn,
    })
    return module.BertUnpadSelfAttention, flash_fn is not None


@lru_cache(maxsize=1)
def _kpgt_class():
    import dgl
    from dgl import function as fn
    from dgl.nn.functional import edge_softmax
    module = _definitions("kpgt/light.py", {"MLP", "Residual", "TripletTransformer"}, {
        "dgl": dgl, "fn": fn, "edge_softmax": edge_softmax,
    })
    return module.TripletTransformer


@lru_cache(maxsize=1)
def _marsgt_class():
    _require_version("torch-geometric", "2.5.3")
    from torch_geometric.nn.conv import MessagePassing
    from torch_geometric.nn.inits import glorot, uniform
    from torch_geometric.utils import softmax
    module = _definitions("marsgt/conv.py", {"HGTConv"}, {
        "MessagePassing": MessagePassing, "glorot": glorot,
        "uniform": uniform, "Softmax": softmax,
    })
    return module.HGTConv


@lru_cache(maxsize=1)
def _molebert_class():
    _require_version("torch-geometric", "2.5.3")
    from torch_geometric.nn import MessagePassing
    from torch_geometric.utils import add_self_loops
    module = _definitions("molebert/model.py", {"GINConv"}, {
        "MessagePassing": MessagePassing, "add_self_loops": add_self_loops,
        "num_bond_type": 6, "num_bond_direction": 3,
    })
    return module.GINConv


def _pyg_class(family):
    _require_version("torch-geometric", "2.5.3")
    suffix = "gcn_conv" if family == "020" else "transformer_conv"
    module = importlib.import_module("torch_geometric.nn.conv." + suffix)
    if Path(module.__file__).read_bytes() != verify_source("pyg/" + suffix + ".py").read_bytes():
        raise ValueError("Installed PyG source differs from the frozen upstream source")
    return module.GCNConv if family == "020" else module.TransformerConv


INIT_NAMES = {
    "002": ("d_model", "d_state", "d_conv", "expand", "dt_rank", "dt_min", "dt_max", "dt_init_floor", "conv_bias", "bias"),
    "007": ("d_model", "l_max", "order", "filter_order", "dropout", "filter_dropout", "emb_dim", "local_order", "modulate", "w", "lr", "wd", "lr_pos_emb"),
}


class CommunityModel(nn.Module):
    family = None

    def __init__(self, *args, **kwargs):
        super().__init__()
        family = self.family
        self.native_path = "native"
        if family == "002":
            values = dict(zip(INIT_NAMES[family], args))
            values.update(kwargs)
            self.native = _mamba_class()(**values, use_fast_path=True)
        elif family == "003":
            cls, flash_available = _dnabert_class()
            self.native = cls(types.SimpleNamespace(hidden_size=args[0], num_attention_heads=args[1], attention_probs_dropout_prob=0.0))
            self.native_path = "native_triton" if flash_available else "upstream_importerror_pytorch_fallback"
        elif family == "007":
            values = dict(zip(INIT_NAMES[family], args))
            values.update(kwargs)
            local_order = values.pop("local_order", 3)
            if local_order != 3:
                raise ValueError("Pinned native Hyena short convolution has kernel size three")
            self.native = _hyena_class()(**values)
        elif family == "014":
            channels, heads = args
            self.native = _enformer_classes().Attention(channels, heads=heads, dim_key=64, dim_value=channels // heads, num_rel_pos_features=channels // heads, dropout=0.0, pos_dropout=0.0, use_tf_gamma=False)
        elif family == "016":
            self.native = _kpgt_class()(*args, **kwargs)
        elif family == "017":
            self.native = _marsgt_class()(*args, **kwargs)
        elif family == "018":
            self.native = _molebert_class()(*args, **kwargs)
        elif family in {"020", "021"}:
            self.native = _pyg_class(family)(*args, **kwargs)
        elif family == "023":
            channels, pool_size, scale = args
            if scale != 2.0:
                raise ValueError("Pinned Enformer pooling initializes attention weights with scale two")
            self.native = _enformer_classes().AttentionPool(channels, pool_size=pool_size)
        else:
            raise ValueError(f"Unsupported community family: {family}")

    def load_canonical_state(self, state):
        mapping = {
            "q_layer.weight": "to_q.weight", "k_layer.weight": "to_k.weight",
            "v_layer.weight": "to_v.weight", "embedding_layer.weight": "to_out.weight",
            "embedding_layer.bias": "to_out.bias", "r_k_layer.weight": "to_rel_k.weight",
            "r_w_bias": "rel_content_bias", "r_r_bias": "rel_pos_bias",
        } if self.family == "014" else {}
        converted = {}
        for key, value in state.items():
            target = mapping.get(key, key)
            if self.family == "023" and key == "logit_linear.weight":
                target, value = "to_attn_logits.weight", value[:, :, None, None]
            if target in converted:
                raise ValueError("Non-bijective source-state mapping")
            converted[target] = value
        expected = self.native.state_dict()
        if set(converted) != set(expected):
            raise ValueError(f"Source state keys differ: missing={sorted(set(expected)-set(converted))}, extra={sorted(set(converted)-set(expected))}")
        for key, value in converted.items():
            if value.shape != expected[key].shape or value.dtype != expected[key].dtype:
                raise ValueError(f"Source state metadata mismatch: {key}")
        self.native.load_state_dict(converted, strict=True)
        for key, value in self.native.state_dict().items():
            if not torch.equal(value, converted[key]):
                raise ValueError(f"Source state value mismatch after load: {key}")

    def prepare_inputs(self, inputs):
        if self.family == "016":
            import dgl
            num_nodes, edge_index, hidden, dist, path = inputs
            graph = dgl.graph((edge_index[0], edge_index[1]), num_nodes=num_nodes, device=hidden.device)
            return graph, hidden, dist, path
        if self.family == "003":
            hidden, mask, alibi = inputs
            batch, length = hidden.shape[:2]
            indices = torch.arange(batch * length, device=hidden.device)
            cumulative = torch.arange(batch + 1, dtype=torch.int32, device=hidden.device) * length
            valid = torch.ones((batch, length), dtype=torch.int64, device=hidden.device)
            return hidden, mask, alibi, cumulative, indices, valid
        return inputs

    def forward(self, *inputs):
        if self.family == "003":
            hidden, mask, alibi, cumulative, indices, valid = inputs
            batch, length, width = hidden.shape
            # The task exposes an additive key mask, not a query-padding mask.
            # Preserve all query outputs and form the native combined bias here,
            # inside the timed forward rather than in input preparation.
            output = self.native(hidden.reshape(-1, width), cumulative, length, indices, valid, alibi + mask)
            return output.reshape(batch, length, width)
        return self.native(*inputs)


def model_class(family):
    return type("Model", (CommunityModel,), {"family": family})
