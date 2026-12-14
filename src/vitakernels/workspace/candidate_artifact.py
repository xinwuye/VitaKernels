"""Source-artifact policy for single-file Level-2 candidate directories."""

from __future__ import annotations

import ast
from pathlib import Path

from vitakernels.sandbox.level2_candidate_source import (
    CandidateSourceError,
    validate_isolated_level2_composition,
)


LEVEL2_SOURCE_SUFFIXES = frozenset(
    {".py", ".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp"}
)
_PROTECTED_ABI_NAMES = frozenset({"Model", "get_init_inputs", "get_inputs"})


class _ModuleBindingVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.names: set[str] = set()
        self.dynamic = False
        self.wildcard_import = False

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names.add(node.id)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.names.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.names.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.names.add(node.name)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.names.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                self.wildcard_import = True
            else:
                self.names.add(alias.asname or alias.name)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in {
            "exec",
            "globals",
            "locals",
            "vars",
        }:
            self.dynamic = True
        self.generic_visit(node)


class _ProtectedRuntimeMutationVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.global_names: set[str] = set()
        self.dynamic = False

    def visit_Global(self, node: ast.Global) -> None:
        self.global_names.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.global_names.update(node.names)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in {
            "exec",
            "globals",
        }:
            self.dynamic = True
        self.generic_visit(node)


def _parse_source(path: Path, role: str) -> ast.Module:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeError) as error:
        raise ValueError(f"Invalid {role} Python source {path}: {error}") from error


def _definition(tree: ast.Module, name: str) -> ast.AST:
    node_type = (
        ast.ClassDef
        if name == "Model"
        else (ast.FunctionDef, ast.AsyncFunctionDef)
    )
    matches = [
        node
        for node in tree.body
        if isinstance(node, node_type) and node.name == name
    ]
    if len(matches) != 1:
        raise ValueError(f"Source must define exactly one top-level {name}")
    return matches[0]


def validate_level2_candidate_abi(
    reference_path: str | Path,
    candidate_path: str | Path,
    *,
    entry_point: str = "ModelNew",
) -> None:
    """Require the candidate's protected ABI definitions to match reference AST."""

    reference = Path(reference_path).resolve()
    candidate = Path(candidate_path).resolve()
    reference_tree = _parse_source(reference, "reference")
    candidate_tree = _parse_source(candidate, "candidate")
    try:
        if validate_isolated_level2_composition(
            reference.read_text(encoding="utf-8"),
            candidate.read_text(encoding="utf-8"),
        ):
            if entry_point != "ModelNew":
                raise ValueError("Isolated Level-2 candidates require entry ModelNew")
            return
    except CandidateSourceError as error:
        raise ValueError(str(error)) from error
    protected_nodes: set[ast.AST] = set()
    for name in sorted(_PROTECTED_ABI_NAMES):
        reference_node = _definition(reference_tree, name)
        candidate_node = _definition(candidate_tree, name)
        if ast.dump(reference_node, include_attributes=False) != ast.dump(
            candidate_node, include_attributes=False
        ):
            raise ValueError(
                f"Candidate {name} definition does not match the reference task"
            )
        protected_nodes.add(candidate_node)

    entry_classes = [
        node
        for node in candidate_tree.body
        if isinstance(node, ast.ClassDef) and node.name == entry_point
    ]
    all_entry_classes = [
        node
        for node in ast.walk(candidate_tree)
        if isinstance(node, ast.ClassDef) and node.name == entry_point
    ]
    if len(entry_classes) != 1 or len(all_entry_classes) != 1:
        raise ValueError(
            f"Candidate must define exactly one static top-level {entry_point}"
        )
    entry_class = entry_classes[0]

    for node in candidate_tree.body:
        if node in protected_nodes:
            continue
        runtime_visitor = _ProtectedRuntimeMutationVisitor()
        runtime_visitor.visit(node)
        protected_globals = sorted(
            runtime_visitor.global_names & (_PROTECTED_ABI_NAMES | {entry_point})
        )
        if protected_globals:
            raise ValueError(
                "Candidate can rebind protected Level-2 global name(s): "
                f"{protected_globals}"
            )
        if runtime_visitor.dynamic:
            raise ValueError(
                "Candidate uses runtime namespace access that can rebind the "
                "protected Level-2 ABI"
            )
        if node is entry_class:
            continue
        visitor = _ModuleBindingVisitor()
        visitor.visit(node)
        protected = sorted(visitor.names & (_PROTECTED_ABI_NAMES | {entry_point}))
        if protected:
            raise ValueError(
                "Candidate rebinds protected Level-2 ABI name(s): "
                f"{protected}"
            )
        if visitor.wildcard_import or visitor.dynamic:
            raise ValueError(
                "Candidate uses an unverifiable module-scope binding mechanism"
            )


def validate_level2_candidate_sources(
    candidate_directory: str | Path,
    *,
    entry_module: str = "candidate.py",
) -> tuple[Path, ...]:
    """Require a source-only candidate bundle with a declared Python entry."""
    root = Path(candidate_directory).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Candidate directory not found: {root}")
    entry = (root / entry_module).resolve()
    if root not in entry.parents or entry.suffix != ".py" or not entry.is_file():
        raise FileNotFoundError(f"Candidate entry module not found: {entry}")

    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Level-2 candidate sources forbid symbolic links: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Unsupported Level-2 candidate artifact: {path}")
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            raise ValueError(
                "Remove Python bytecode caches before finalization: " f"{path}"
            )
        if path.suffix.lower() not in LEVEL2_SOURCE_SUFFIXES:
            raise ValueError(
                "Level-2 final artifacts accept source files only; "
                f"unsupported file: {path}"
            )
        files.append(path)
    if not files:
        raise ValueError("Level-2 candidate source bundle is empty")
    return tuple(files)
