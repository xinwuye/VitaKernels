"""Contract-driven Level-2 inputs; the model implementation remains in task.py."""

from pathlib import Path

from vitakernels.inputs.level2 import (
    generate_case as _generate_case,
    plan_case,
    validate_case,
)


def generate_case(*, case, contract, device):
    return _generate_case(
        case=case,
        contract=contract,
        device=device,
        task_module_path=Path(__file__).with_name("task.py"),
    )


__all__ = ["plan_case", "generate_case", "validate_case"]
