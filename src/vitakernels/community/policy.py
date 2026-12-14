"""Resolve the paper's performance baseline without changing the task ABI."""

from dataclasses import asdict, dataclass
import hashlib
import json

from .catalog import FAMILIES, ROOT


@dataclass(frozen=True)
class TimingReference:
    policy: str
    implementation: str
    backend: str
    family: str
    paper_validation_waiver: bool = False

    def metadata(self):
        return {**asdict(self), "correctness_reference": "explicit",
                "apply_historical_waiver": False}

    def model_type(self):
        if self.implementation == "explicit":
            return None
        if not (ROOT / "upstream").is_dir():
            raise FileNotFoundError(
                "Community sources not installed. Review THIRD_PARTY.md and run "
                "'vitakernels community', or explicitly select --reference explicit."
            )
        if self.family == "003":
            from .pytorch_fallback import dnabert_pytorch_model_factory
            return dnabert_pytorch_model_factory()(self.family)
        from .models import model_class
        return model_class(self.family)


def resolve_reference(task, policy="paper"):
    if policy not in {"paper", "explicit"}:
        raise ValueError(f"Unknown reference policy: {policy}")
    family = task.task_id[:3]
    if policy == "explicit" or task.suite.name != "level2" or family not in FAMILIES:
        return TimingReference(policy, "explicit", "pytorch", family)

    lock = json.loads((ROOT / "sources.lock.json").read_bytes())
    records = [row for row in lock["tasks"] if row["task_id"] == task.task_id]
    if len(records) != 1:
        raise ValueError(f"Missing or duplicate reference binding for {task.task_id}")
    row = records[0]
    if (task.source_path != task.suite.repository_root / row["canonical_source"] or
            hashlib.sha256(task.source_path.read_bytes()).hexdigest() != row["canonical_source_sha256"]):
        raise ValueError(f"Community reference binding changed for {task.task_id}")
    backend = "upstream_pytorch_fallback" if family == "003" else "community_library"
    return TimingReference(policy, "community", backend, family, family in {"017", "020"})
