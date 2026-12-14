"""Runtime loading and input isolation for contract-driven task evaluation."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import os
import random
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, ClassVar, Iterator

import numpy as np
import torch

from vitakernels.evaluation.graph_transport import clone_dgl_graph, is_dgl_graph, iter_dgl_graph_tensors

from vitakernels.evaluation.schema import CaseSpec, TaskContract


def _module_is_within(module: ModuleType, roots: tuple[Path, ...]) -> bool:
    locations: list[Path] = []
    module_file = getattr(module, "__file__", None)
    if isinstance(module_file, (str, os.PathLike)):
        locations.append(Path(module_file).resolve())
    module_path = getattr(module, "__path__", None)
    try:
        path_items = iter(module_path) if module_path is not None else ()
    except TypeError:
        path_items = ()
    locations.extend(
        Path(item).resolve()
        for item in path_items
        if isinstance(item, (str, os.PathLike))
    )
    return any(
        root == location or root in location.parents
        for root in roots
        for location in locations
    )


@dataclass
class LocalModuleNamespace:
    """Switch task-local imports without sharing reference bundle modules."""

    _active: ClassVar[LocalModuleNamespace | None] = None

    roots: tuple[Path, ...]
    modules: dict[str, ModuleType] = field(default_factory=dict)

    @classmethod
    def capture_current(cls, *roots: str | Path) -> "LocalModuleNamespace":
        namespace = cls(tuple(Path(root).resolve() for root in roots))
        namespace.capture()
        return namespace

    def capture(self) -> None:
        self.modules.update(
            {
                name: module
                for name, module in tuple(sys.modules.items())
                if module is not None and _module_is_within(module, self.roots)
            }
        )

    def deactivate(self) -> None:
        for name in self.modules:
            sys.modules.pop(name, None)

    def _install(self, *others: "LocalModuleNamespace") -> None:
        names = set(self.modules)
        roots = set(self.roots)
        for other in others:
            names.update(other.modules)
            roots.update(other.roots)
        for name in names:
            sys.modules.pop(name, None)
        root_strings = {str(root) for root in roots}
        sys.path[:] = [item for item in sys.path if item not in root_strings]
        ordered_roots = sorted(
            self.roots,
            key=lambda root: (root.name != "bundle", str(root)),
        )
        for root in reversed(ordered_roots):
            sys.path.insert(0, str(root))
        sys.modules.update(self.modules)

    @contextmanager
    def activated(self, *others: "LocalModuleNamespace") -> Iterator[None]:
        previous = LocalModuleNamespace._active
        if previous is self:
            # The reference stays installed throughout an evaluation. Nested
            # input generation and timing must not rescan the module registry.
            yield
            return
        if previous is not None:
            previous.capture()
            others = (*others, previous)
        self._install(*others)
        LocalModuleNamespace._active = self
        try:
            yield
        finally:
            try:
                self.capture()
            finally:
                LocalModuleNamespace._active = previous
                if previous is not None:
                    previous._install(self)


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class ReproducibleRngState:
    """RNG state immediately before a model constructor is invoked."""

    python_state: object
    numpy_state: tuple[Any, ...]
    torch_cpu_state: torch.Tensor
    torch_cuda_state: torch.Tensor | None
    cuda_device_index: int | None


def capture_reproducible_rng_state(
    device: torch.device | str,
) -> ReproducibleRngState:
    resolved = torch.device(device)
    cuda_state: torch.Tensor | None = None
    cuda_device_index: int | None = None
    if resolved.type == "cuda":
        if resolved.index is None:
            raise ValueError("RNG capture requires an explicit CUDA device index")
        cuda_device_index = resolved.index
        cuda_state = torch.cuda.get_rng_state(resolved).clone()
    return ReproducibleRngState(
        python_state=random.getstate(),
        numpy_state=np.random.get_state(),
        torch_cpu_state=torch.get_rng_state().clone(),
        torch_cuda_state=cuda_state,
        cuda_device_index=cuda_device_index,
    )


def restore_reproducible_rng_state(state: ReproducibleRngState) -> None:
    random.setstate(state.python_state)
    np.random.set_state(state.numpy_state)
    torch.set_rng_state(state.torch_cpu_state)
    if state.torch_cuda_state is not None:
        if state.cuda_device_index is None:
            raise ValueError("CUDA RNG state is missing its device index")
        torch.cuda.set_rng_state(
            state.torch_cuda_state,
            device=state.cuda_device_index,
        )


def _module_name(path: Path, role: str) -> str:
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    return f"_vitakernels_{role}_{digest}"


def load_module(path: str | Path, *, role: str) -> ModuleType:
    module_path = Path(path).resolve()
    if not module_path.is_file():
        raise FileNotFoundError(f"Required Python module not found: {module_path}")

    task_dir = module_path.parent
    search_paths = [task_dir]
    bundle_dir = task_dir / "bundle"
    if bundle_dir.is_dir():
        search_paths.insert(0, bundle_dir)
    for search_path in reversed(search_paths):
        search_path_str = str(search_path)
        if search_path_str not in sys.path:
            sys.path.insert(0, search_path_str)

    name = _module_name(module_path, role)
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to construct import spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def load_task_and_generator(
    task_dir: str | Path,
    contract: TaskContract,
) -> tuple[ModuleType, ModuleType]:
    directory = Path(task_dir).resolve()
    task_module = load_module(directory / contract.model.module, role="task")
    generator_module = load_module(
        directory / contract.generator.module, role="generator"
    )

    required_task_symbols = [contract.model.class_name]
    if contract.model.initialization.provider == "task_function":
        required_task_symbols.append(contract.model.initialization.function)
    for symbol in required_task_symbols:
        if not hasattr(task_module, symbol):
            raise AttributeError(
                f"Task module {directory} is missing required symbol {symbol!r}"
            )

    for symbol in (
        contract.generator.plan_function,
        contract.generator.generate_function,
        contract.generator.validate_function,
    ):
        if not hasattr(generator_module, symbol):
            raise AttributeError(
                f"Generator module {directory} is missing required symbol {symbol!r}"
            )
        if not callable(getattr(generator_module, symbol)):
            raise TypeError(
                f"Generator symbol {symbol!r} is not callable in {directory}"
            )
    return task_module, generator_module


def instantiate_model(
    task_module: ModuleType,
    contract: TaskContract,
    *,
    init_seed: int,
    device: torch.device | str,
) -> torch.nn.Module:
    model_class = getattr(task_module, contract.model.class_name)
    return instantiate_model_class(
        task_module,
        model_class,
        contract,
        init_seed=init_seed,
        device=device,
    )


def _resolve_init_arguments(
    task_module: ModuleType,
    contract: TaskContract,
) -> list[Any] | tuple[Any, ...]:
    init_spec = contract.model.initialization
    if init_spec.provider == "task_function":
        provider = getattr(task_module, init_spec.function)
        init_arguments = provider()
    else:
        init_arguments = list(init_spec.arguments)
    if not isinstance(init_arguments, (list, tuple)):
        raise TypeError(
            f"Model initializer for {contract.task_id} must return list or tuple, "
            f"got {type(init_arguments).__name__}"
        )
    return init_arguments


def instantiate_reference_model(
    task_module: ModuleType,
    contract: TaskContract,
    *,
    init_seed: int,
    device: torch.device | str,
    capture_worker_arguments: bool = True,
) -> tuple[torch.nn.Module, tuple[Any, ...], ReproducibleRngState]:
    """Construct a reference and capture trusted candidate constructor inputs."""
    set_reproducible_seed(init_seed)
    init_arguments = _resolve_init_arguments(task_module, contract)
    worker_arguments = (
        tuple(copy.deepcopy(init_arguments)) if capture_worker_arguments else ()
    )
    constructor_rng_state = capture_reproducible_rng_state(device)
    model_class = getattr(task_module, contract.model.class_name)
    model = model_class(*init_arguments)
    if not isinstance(model, torch.nn.Module):
        raise TypeError(
            f"{contract.model.class_name} did not construct torch.nn.Module"
        )
    model.eval()
    return model.to(device=device), worker_arguments, constructor_rng_state


def instantiate_model_class(
    task_module: ModuleType,
    model_class: type[torch.nn.Module],
    contract: TaskContract,
    *,
    init_seed: int,
    device: torch.device | str,
) -> torch.nn.Module:
    set_reproducible_seed(init_seed)
    init_arguments = _resolve_init_arguments(task_module, contract)

    model = model_class(*init_arguments)
    if not isinstance(model, torch.nn.Module):
        raise TypeError(
            f"{contract.model.class_name} did not construct torch.nn.Module"
        )
    model.eval()
    return model.to(device=device)


def generate_validated_inputs(
    generator_module: ModuleType,
    contract: TaskContract,
    case: CaseSpec,
    *,
    device: torch.device | str,
) -> tuple[Any, ...]:
    generate: Callable[..., Any] = getattr(
        generator_module, contract.generator.generate_function
    )
    validate: Callable[..., Any] = getattr(
        generator_module, contract.generator.validate_function
    )
    generated = generate(case=case, contract=contract, device=torch.device(device))
    if not isinstance(generated, (list, tuple)):
        raise TypeError(
            f"Generator for {contract.task_id} must return positional args as list or tuple, "
            f"got {type(generated).__name__}"
        )
    inputs = tuple(generated)
    validation_result = validate(inputs=inputs, case=case, contract=contract)
    if validation_result is not None:
        raise TypeError(
            f"Validator for {contract.task_id} must return None on success, "
            f"got {type(validation_result).__name__}"
        )
    expected_device = torch.device(device)
    tensor_leaves = list(iter_tensor_leaves(inputs))
    if not tensor_leaves:
        raise RuntimeError(
            f"Generator for {contract.task_id} produced no tensor inputs"
        )
    for path, tensor in tensor_leaves:
        if tensor.device != expected_device:
            raise ValueError(
                f"Generated tensor {path} is on {tensor.device}, expected {expected_device}"
            )
    return inputs


def clone_inputs(inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    def clone(value: Any) -> Any:
        if torch.is_tensor(value):
            return value.clone()
        if is_dgl_graph(value):
            return clone_dgl_graph(value)
        if isinstance(value, tuple):
            return tuple(clone(item) for item in value)
        if isinstance(value, list):
            return [clone(item) for item in value]
        if isinstance(value, dict):
            return {key: clone(item) for key, item in value.items()}
        return copy.deepcopy(value)

    try:
        cloned = clone(inputs)
    except Exception as error:
        raise RuntimeError(
            "Unable to deep-clone model inputs for execution isolation"
        ) from error
    if not isinstance(cloned, tuple) or len(cloned) != len(inputs):
        raise RuntimeError("Deep-cloned inputs changed positional argument structure")
    return cloned


def iter_tensor_leaves(
    value: Any, path: str = "$", _seen: set[int] | None = None
) -> Iterator[tuple[str, torch.Tensor]]:
    if torch.is_tensor(value):
        yield path, value
        return
    if isinstance(value, (str, bytes, int, float, bool, type(None))):
        return

    seen = _seen if _seen is not None else set()
    object_id = id(value)
    if object_id in seen:
        return
    seen.add(object_id)

    if isinstance(value, dict):
        for key, item in value.items():
            yield from iter_tensor_leaves(item, f"{path}[{key!r}]", seen)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from iter_tensor_leaves(item, f"{path}[{index}]", seen)
    elif is_dgl_graph(value):
        yield from iter_dgl_graph_tensors(value, path)
    elif hasattr(value, "__dict__"):
        for key, item in vars(value).items():
            yield from iter_tensor_leaves(item, f"{path}.{key}", seen)


def assert_cloned_tensor_storage_is_disjoint(
    original: tuple[Any, ...],
    cloned: tuple[Any, ...],
) -> None:
    original_leaves = list(iter_tensor_leaves(original))
    cloned_leaves = list(iter_tensor_leaves(cloned))
    original_paths = [path for path, _ in original_leaves]
    cloned_paths = [path for path, _ in cloned_leaves]
    if original_paths != cloned_paths:
        raise RuntimeError("Cloned inputs changed tensor-leaf structure")
    for (path, source), (_, target) in zip(original_leaves, cloned_leaves, strict=True):
        if source.untyped_storage().data_ptr() == target.untyped_storage().data_ptr():
            raise RuntimeError(
                f"Cloned input tensor still aliases source storage at {path}"
            )
