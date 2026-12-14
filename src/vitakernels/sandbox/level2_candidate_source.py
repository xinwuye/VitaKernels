"""Canonical, namespace-isolated composition of Level-2 full-file candidates."""

from __future__ import annotations

import ast
import hashlib


PROTECTED_REFERENCE_NAMES = frozenset(
    {"Model", "get_init_inputs", "get_inputs"}
)
_PROTECTED_HELPERS = frozenset({"get_init_inputs", "get_inputs"})
_SOURCE_BINDING = "_VITAKERNELS_GENERATED_SOURCE_V1"
_LOADER_BINDING = "_vitakernels_load_generated_v1"

# This scaffold is validated structurally before a worker executes it. Generated
# bindings live only in the child module; inherited reference methods retain
# their original globals. The in-memory source cache supports inspect/Triton.
_NAMESPACE_LOADER = '''\
def _vitakernels_load_generated_v1(reference_namespace, source):
    import builtins
    import hashlib
    import importlib.util
    import linecache
    import sys
    import types

    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    name = reference_namespace.get("__name__", "vitakernels_candidate")
    name = name + ".__vitakernels_generated_" + digest[:16]
    origin = reference_namespace.get("__file__", "candidate.py")
    filename = origin + ".generated_" + digest[:16] + ".py"
    module = types.ModuleType(name)
    module.__dict__.update(reference_namespace)
    module.__name__ = name
    module.__file__ = filename
    module.__package__ = reference_namespace.get("__package__", "")
    class SourceLoader:
        def get_source(self, fullname):
            if fullname != name:
                raise ImportError(fullname)
            return source
    module.__loader__ = SourceLoader()
    module.__spec__ = importlib.util.spec_from_loader(name, loader=module.__loader__, origin=filename)
    module.__dict__.pop("__cached__", None)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        builtins.exec(builtins.compile(source, filename, "exec", dont_inherit=True), module.__dict__)
        return module.ModelNew
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise

ModelNew = _vitakernels_load_generated_v1(
    {key: value for key, value in globals().items()
     if key not in {"_VITAKERNELS_GENERATED_SOURCE_V1", "_vitakernels_load_generated_v1"}},
    _VITAKERNELS_GENERATED_SOURCE_V1,
)
del _vitakernels_load_generated_v1
del _VITAKERNELS_GENERATED_SOURCE_V1
'''


class CandidateSourceError(RuntimeError):
    """Raised when generated source cannot be mapped to the Level-2 ABI."""


class _ModelRenamer(ast.NodeTransformer):
    """Mechanically rename the sole generated Model and its references."""

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        if node.name == "Model":
            node.name = "ModelNew"
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == "Model":
            node.id = "ModelNew"
        return node


class _ModuleBindingVisitor(ast.NodeVisitor):
    """Collect bindings made in module scope, excluding nested local scopes."""

    def __init__(self) -> None:
        self.names: set[str] = set()
        self.has_wildcard_import = False
        self.has_dynamic_namespace_access = False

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
                self.has_wildcard_import = True
            else:
                self.names.add(alias.asname or alias.name)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in {
            "exec",
            "globals",
            "locals",
            "vars",
        }:
            self.has_dynamic_namespace_access = True
        self.generic_visit(node)


class _ProtectedRuntimeMutationVisitor(ast.NodeVisitor):
    """Reject generated code that can mutate protected globals at runtime."""

    def __init__(self) -> None:
        self.global_names: set[str] = set()
        self.has_dynamic_namespace_access = False

    def visit_Global(self, node: ast.Global) -> None:
        self.global_names.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.global_names.update(node.names)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in {
            "exec",
            "globals",
        }:
            self.has_dynamic_namespace_access = True
        self.generic_visit(node)


def _parse(source: str, label: str) -> ast.Module:
    try:
        return ast.parse(source, filename=label)
    except SyntaxError as error:
        raise CandidateSourceError(f"{label} is not valid Python: {error}") from error


def _top_level_classes(tree: ast.Module, name: str) -> list[ast.ClassDef]:
    return [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == name
    ]


def _all_classes(tree: ast.Module, name: str) -> list[ast.ClassDef]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == name
    ]


def _top_level_functions(tree: ast.Module, name: str) -> list[ast.AST]:
    return [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    ]


def _without_nodes(source: str, nodes: set[ast.AST]) -> str:
    lines = source.splitlines(keepends=True)
    removed: set[int] = set()
    for node in nodes:
        decorators = getattr(node, "decorator_list", ())
        start = min([node.lineno, *(item.lineno for item in decorators)])
        removed.update(range(start - 1, node.end_lineno or node.lineno))
    return "".join(
        line for index, line in enumerate(lines) if index not in removed
    )


def _validate_generated_bindings(tree: ast.Module, label: str) -> None:
    runtime_visitor = _ProtectedRuntimeMutationVisitor()
    runtime_visitor.visit(tree)
    protected_globals = sorted(
        runtime_visitor.global_names & (PROTECTED_REFERENCE_NAMES | {"ModelNew"})
    )
    if protected_globals:
        raise CandidateSourceError(
            f"{label} can rebind protected Level-2 global name(s): "
            f"{protected_globals}"
        )
    if runtime_visitor.has_dynamic_namespace_access:
        raise CandidateSourceError(
            f"{label} uses dynamic namespace access that can rebind the protected "
            "Level-2 ABI"
        )

    for helper in _PROTECTED_HELPERS:
        count = len(_top_level_functions(tree, helper))
        if count > 1:
            raise CandidateSourceError(
                f"{label} defines multiple top-level {helper}() helpers"
            )

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in {"Model", "ModelNew"}:
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name in _PROTECTED_HELPERS
        ):
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        visitor = _ModuleBindingVisitor()
        visitor.visit(node)
        protected = sorted(visitor.names & (PROTECTED_REFERENCE_NAMES | {"ModelNew"}))
        if protected:
            raise CandidateSourceError(
                f"{label} binds protected Level-2 name(s) outside canonical "
                f"definitions: {protected}"
            )
        if visitor.has_wildcard_import:
            raise CandidateSourceError(
                f"{label} uses a module-scope wildcard import that can shadow "
                "the protected Level-2 ABI"
            )
        if visitor.has_dynamic_namespace_access:
            raise CandidateSourceError(
                f"{label} uses dynamic module-namespace access that can shadow "
                "the protected Level-2 ABI"
            )


def normalize_generated_level2_source(
    source: str,
    *,
    label: str = "generated candidate",
) -> str:
    """Return generated source with exactly one static top-level ModelNew.

    A sole ``Model`` is mechanically renamed. If unique ``Model`` and
    ``ModelNew`` classes coexist, the explicitly named ``ModelNew`` wins and the
    generated ``Model`` is discarded unless referenced by the implementation.
    Such a base remains private to the generated module, never the public ABI.
    Protected helper function definitions are
    retained here for search context, then removed during trusted composition.
    """

    tree = _parse(source, label)
    models = _top_level_classes(tree, "Model")
    model_news = _top_level_classes(tree, "ModelNew")
    if len(_all_classes(tree, "Model")) != len(models) or len(
        _all_classes(tree, "ModelNew")
    ) != len(model_news):
        raise CandidateSourceError(
            f"{label} contains a nested Model or ModelNew definition; the entry "
            "class must be static and top-level"
        )
    if len(models) > 1 or len(model_news) > 1:
        raise CandidateSourceError(
            f"{label} has ambiguous entry classes: "
            f"Model={len(models)}, ModelNew={len(model_news)}"
        )
    _validate_generated_bindings(tree, label)

    needs_generated_model = bool(models) and any(
        isinstance(child, ast.Name)
        and child.id == "Model"
        and isinstance(child.ctx, ast.Load)
        for node in tree.body
        if node not in models
        and not (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in _PROTECTED_HELPERS
        )
        for child in ast.walk(node)
    )
    if len(model_news) == 1:
        normalized = (
            _without_nodes(source, set(models))
            if models and not needs_generated_model
            else source
        )
    elif len(models) == 1:
        renamed = _ModelRenamer().visit(tree)
        ast.fix_missing_locations(renamed)
        normalized = ast.unparse(renamed) + "\n"
    else:
        raise CandidateSourceError(
            f"{label} must define one top-level Model or ModelNew class"
        )

    final_tree = _parse(normalized, f"normalized {label}")
    if len(_top_level_classes(final_tree, "ModelNew")) != 1:
        raise CandidateSourceError(
            f"Normalized {label} does not define exactly one ModelNew"
        )
    if _top_level_classes(final_tree, "Model") and not needs_generated_model:
        raise CandidateSourceError(f"Normalized {label} still defines Model")
    _validate_generated_bindings(final_tree, f"normalized {label}")
    return normalized.rstrip() + "\n"


def compose_trusted_level2_candidate(
    reference_source: str,
    generated_source: str,
    *,
    generated_label: str,
    section_label: str,
) -> str:
    """Keep reference globals intact and export the private candidate entry."""

    reference_tree = _parse(reference_source, "reference task")
    reference_bindings = _ModuleBindingVisitor()
    reference_bindings.visit(reference_tree)
    if reference_bindings.names & {_SOURCE_BINDING, _LOADER_BINDING, "ModelNew"}:
        raise CandidateSourceError("Reference task conflicts with composer bindings")
    for name in ("Model", "get_init_inputs", "get_inputs"):
        definitions = (
            _top_level_classes(reference_tree, name)
            if name == "Model"
            else _top_level_functions(reference_tree, name)
        )
        if len(definitions) != 1:
            raise CandidateSourceError(
                f"Reference task must define exactly one top-level {name}"
            )

    normalized = normalize_generated_level2_source(
        generated_source,
        label=generated_label,
    )
    generated_tree = _parse(normalized, f"normalized {generated_label}")
    generated_removed = {
        node
        for node in generated_tree.body
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in _PROTECTED_HELPERS
        )
    }
    generated = _without_nodes(normalized, generated_removed).rstrip() + "\n"
    return (
        reference_source.rstrip()
        + f"\n\n# ---- {section_label} generated implementation ----\n"
        + f"{_SOURCE_BINDING} = {generated!r}\n\n"
        + _NAMESPACE_LOADER
    )


def validate_isolated_level2_composition(
    reference_source: str, candidate_source: str,
) -> bool:
    """Accept only the exact trusted scaffold, not arbitrary exec-based wrappers.

    Return False for legacy flat artifacts, which retain their existing checks.
    """
    tree = _parse(candidate_source, "standardized Level-2 candidate")
    matches = [
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == _SOURCE_BINDING
                for target in node.targets)
    ]
    if not matches:
        return False
    if len(matches) != 1 or not isinstance(matches[0].value, ast.Constant) or not isinstance(
        matches[0].value.value, str
    ):
        raise CandidateSourceError("Invalid isolated candidate source binding")
    expected = compose_trusted_level2_candidate(
        reference_source,
        matches[0].value.value,
        generated_label="isolated candidate payload",
        section_label="Agent",
    )
    if ast.dump(tree, include_attributes=False) != ast.dump(
        _parse(expected, "expected isolated candidate"), include_attributes=False
    ):
        raise CandidateSourceError("Isolated candidate scaffold or reference was modified")
    return True


def isolated_generated_source(candidate_source: str) -> str | None:
    """Extract payload only from an intact canonical scaffold, without execution.

    This establishes the embedded source/container relationship, not that the
    reference prefix is authoritative. ABI validation checks that separately.
    """
    if _SOURCE_BINDING not in candidate_source:
        return None
    tree = _parse(candidate_source, "candidate source")
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == _SOURCE_BINDING
            for target in node.targets
        ):
            reference = ast.unparse(ast.Module(body=tree.body[:index], type_ignores=[]))
            validate_isolated_level2_composition(reference, candidate_source)
            return node.value.value
    return None


def isolated_source_filename(candidate_path: str, generated_source: str) -> str:
    """Map a canonical embedded payload to its worker traceback filename."""
    digest = hashlib.sha256(generated_source.encode("utf-8")).hexdigest()
    return candidate_path + ".generated_" + digest[:16] + ".py"
