"""Explicit selection of DNABERT's unchanged upstream PyTorch branch."""

from __future__ import annotations

import hashlib
import json
import types

from .catalog import ROOT


BACKEND = "user_selected_upstream_pytorch_fallback"


def source_receipt():
    lock = json.loads((ROOT / "sources.lock.json").read_text())
    selected = {"dnabert2/bert_layers.py", "dnabert2/bert_padding.py"}
    sources = [row for row in lock["sources"] if row["path"] in selected]
    if len(sources) != len(selected):
        raise ValueError("Incomplete pinned DNABERT fallback sources")
    for row in sources:
        if hashlib.sha256((ROOT / "upstream" / row["path"]).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Pinned fallback source changed: " + row["path"])
    return {"backend": BACKEND, "selection": "explicit_user_authorization_not_import_failure",
            "sources": sources, "upstream_definitions_modified": False,
            "native_triton_forward_executed": False, "additional_dtype_casts": False,
            "native_triton_numerical_equivalence_claimed": False}


def dnabert_pytorch_model_factory(*, event_sink=None):
    import torch
    from .models import CommunityModel, _definitions, _module_from_file, verify_source

    if torch.__version__ != "2.3.1+cu121":
        raise ValueError("The fallback comparison must retain PyTorch2.3.1+cu121")
    provenance = source_receipt()
    padding = _module_from_file("vitakernels_dnabert_pytorch_padding", verify_source("dnabert2/bert_padding.py"))
    # Load the exact same upstream class, selecting only its existing fallback.
    native_class = _definitions("dnabert2/bert_layers.py", {"BertUnpadSelfAttention"}, {
        "pad_input": padding.pad_input, "unpad_input_only": padding.unpad_input_only,
        "flash_attn_qkvpacked_func": None,
    }).BertUnpadSelfAttention
    if event_sink is not None:
        event_sink("authorized_pytorch_fallback_selected", **provenance,
                   torch=torch.__version__, matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                   cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                   float32_matmul_precision=torch.get_float32_matmul_precision())

    class Model(CommunityModel):
        family = "003"

        def __init__(self, *args):
            torch.nn.Module.__init__(self)
            if native_class.forward.__globals__["flash_attn_qkvpacked_func"] is not None:
                raise ValueError("The explicitly selected fallback branch changed")
            self.native = native_class(types.SimpleNamespace(
                hidden_size=args[0], num_attention_heads=args[1], attention_probs_dropout_prob=0.0))
            self.native_path = BACKEND

    def factory(family):
        if family != "003":
            raise ValueError("The fallback authorization cannot replace another family")
        return Model

    return factory
