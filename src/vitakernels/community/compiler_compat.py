"""Explicit, separately recorded compiler-API port of pinned DNABERT Triton."""

from __future__ import annotations

import ast
import copy
import difflib
import hashlib
import importlib.metadata
import json
from pathlib import Path
import types

from .catalog import ROOT


def transpose_port(source):
    """Change only the five deprecated tl.dot transpose keyword calls."""
    tree = ast.parse(source)
    expected = copy.deepcopy(tree)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    changes = []

    class Port(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if not (isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "tl" and node.func.attr == "dot"):
                return node
            transpose = [k for k in node.keywords if k.arg in {"trans_a", "trans_b"}]
            if not transpose:
                return node
            if len(transpose) != 1 or len(node.args) != 2 or len(node.keywords) != 1:
                raise ValueError("Unexpected legacy dot signature")
            keyword = transpose[0]
            if not isinstance(keyword.value, ast.Constant) or keyword.value.value is not True:
                raise ValueError("Unexpected legacy transpose flag")
            operand = 0 if keyword.arg == "trans_a" else 1
            node.args[operand] = ast.Call(
                func=ast.Attribute(value=ast.Name(id="tl", ctx=ast.Load()), attr="trans", ctx=ast.Load()),
                args=[node.args[operand]], keywords=[])
            node.keywords = []
            start = offsets[node.lineno - 1] + node.col_offset
            end = offsets[node.end_lineno - 1] + node.end_col_offset
            changes.append({"line": node.lineno, "start": start, "end": end,
                            "before": source[start:end], "after": ast.unparse(node)})
            return node

    Port().visit(expected)
    if len(changes) != 5 or [c["before"] for c in changes].count("tl.dot(q, k, trans_b=True)") != 2:
        raise ValueError("Expected exactly the five pinned transpose-interface changes")
    adapted = source
    for change in sorted(changes, key=lambda c: c["start"], reverse=True):
        adapted = adapted[:change["start"]] + change["after"] + adapted[change["end"]:]
    if ast.dump(ast.parse(adapted), include_attributes=False) != ast.dump(expected, include_attributes=False):
        raise ValueError("Compatibility port changed more than the approved compiler interface")
    return adapted, changes


def prepare_dnabert_port(destination):
    source_path = ROOT / "upstream/dnabert2/flash_attn_triton.py"
    raw = source_path.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    lock = json.loads((ROOT / "sources.lock.json").read_text())
    pin = next(r for r in lock["sources"] if r["path"] == "dnabert2/flash_attn_triton.py")
    if source_sha != pin["sha256"]:
        raise ValueError("Pristine DNABERT source no longer matches its upstream pin")
    source = raw.decode()
    adapted, changes = transpose_port(source)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "flash_attn_triton_compat.py"
    patch = "".join(difflib.unified_diff(source.splitlines(True), adapted.splitlines(True),
                                      fromfile="pinned/flash_attn_triton.py", tofile="compat/flash_attn_triton.py"))
    for target, content in ((path, adapted), (destination / "compiler_interface.patch", patch)):
        if target.exists():
            if target.read_text() != content:
                raise ValueError("Refusing to replace prior compiler-port evidence")
        else:
            with target.open("x") as stream:
                stream.write(content)
    return path, {"kind": "minimal_tl_dot_transpose_interface_port",
                  "pristine_source_sha256": source_sha,
                  "adapted_source_sha256": hashlib.sha256(adapted.encode()).hexdigest(),
                  "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
                  "adapted_source": str(path.resolve()), "changes": changes,
                  "native_algorithm_or_dtype_changed": False,
                  "backward_execution_validated": False}


def dnabert_model_factory(path, *, event_sink=None, expected_triton_version="2.3.1"):
    """Use the explicitly ported source, with no fallback or package monkeypatch."""
    def event(name, **fields):
        if event_sink is not None:
            event_sink(name, **fields)

    if (expected_triton_version not in {"2.3.1", "2.1.0", "2.2.0"}
            or importlib.metadata.version("triton") != expected_triton_version):
        raise ValueError("DNABERT compiler version differs from the explicitly pinned environment")
    event("torch_import_started")
    import torch
    from .models import CommunityModel, _definitions, _module_from_file, verify_source
    event("torch_and_adapter_import_completed", torch=torch.__version__)

    padding = _module_from_file("vitakernels_dnabert_compat_padding", verify_source("dnabert2/bert_padding.py"))
    event("native_padding_import_completed")
    event("native_triton_module_import_started", path=str(path))
    flash = _module_from_file("vitakernels_dnabert_explicit_compiler_port", path)
    event("native_triton_module_import_completed")
    native_class = _definitions("dnabert2/bert_layers.py", {"BertUnpadSelfAttention"}, {
        "pad_input": padding.pad_input, "unpad_input_only": padding.unpad_input_only,
        "flash_attn_qkvpacked_func": flash.flash_attn_qkvpacked_func,
    }).BertUnpadSelfAttention
    event("native_attention_definition_loaded")

    class Model(CommunityModel):
        family = "003"

        def __init__(self, *args):
            torch.nn.Module.__init__(self)
            self.native = native_class(types.SimpleNamespace(
                hidden_size=args[0], num_attention_heads=args[1], attention_probs_dropout_prob=0.0))
            self.native_path = "native_triton_explicit_compiler_interface_port"

    def factory(family):
        if family != "003":
            raise ValueError("DNABERT compiler port cannot replace another reference")
        return Model

    return factory
