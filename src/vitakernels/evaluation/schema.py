"""Strict schemas for test-data contracts and concrete case packs."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_serializer, model_validator


NonEmptyStr = Annotated[str, Field(min_length=1)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class EvaluationSetName(str, Enum):
    DEVELOPMENT = "development"
    FINAL_EVALUATION = "final_evaluation"


class CasePurpose(str, Enum):
    CORRECTNESS = "correctness"
    PERFORMANCE = "performance"


class ControlStatus(str, Enum):
    FIXED = "fixed"
    VARIABLE = "variable"
    NOT_APPLICABLE = "not_applicable"


class DimensionStatus(str, Enum):
    FIXED = "fixed"
    VARIABLE = "variable"
    MIXED = "mixed"
    NOT_APPLICABLE = "not_applicable"


class DiversityDimension(str, Enum):
    INPUT_VALUE_DOMAIN_DISTRIBUTION = "input_value_domain_distribution"
    SHAPE = "shape"
    BATCH = "batch"
    PARAMETER_VALUES = "parameter_values"
    INITIALIZATION = "initialization"
    DTYPE = "dtype"
    LAYOUT = "layout"
    MASK = "mask"
    SPARSITY = "sparsity"
    RAGGEDNESS = "raggedness"
    TOKEN_CONTENT = "token_content"
    GRAPH_TOPOLOGY = "graph_topology"
    GRAPH_SIZE = "graph_size"
    GEOMETRY = "geometry"
    TRANSFORMATIONS = "transformations"
    NOISE_CORRUPTION = "noise_corruption"
    MISSINGNESS = "missingness"
    ZERO_PATTERN = "zero_pattern"
    DYNAMIC_RANGE = "dynamic_range"
    CROSS_FIELD_DEPENDENCIES = "cross_field_dependencies"


class DomainKind(str, Enum):
    INTEGER = "integer"
    FLOAT = "float"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"


class ControlCategory(str, Enum):
    SHAPE = "shape"
    BATCH = "batch"
    INPUT_VALUE = "input_value"
    DISTRIBUTION = "distribution"
    DTYPE = "dtype"
    LAYOUT = "layout"
    MASK = "mask"
    SPARSITY = "sparsity"
    RAGGEDNESS = "raggedness"
    TOKEN_CONTENT = "token_content"
    GRAPH_TOPOLOGY = "graph_topology"
    GRAPH_SIZE = "graph_size"
    GEOMETRY = "geometry"
    TRANSFORMATION = "transformation"
    NOISE = "noise"
    MISSINGNESS = "missingness"
    ZERO_PATTERN = "zero_pattern"
    DYNAMIC_RANGE = "dynamic_range"
    EVALUATION_STATE = "evaluation_state"
    OTHER = "other"


class EvidenceKind(str, Enum):
    TASK_SOURCE = "task_source"
    BUNDLE_SOURCE = "bundle_source"
    OFFICIAL_REPOSITORY = "official_repository"
    COMMUNITY_SOURCE = "community_source"
    PAPER = "paper"
    EXISTING_AUDIT = "existing_audit"
    BENCHMARK_POLICY = "benchmark_policy"


class InputKind(str, Enum):
    TENSOR = "tensor"
    SCALAR = "scalar"
    MAPPING = "mapping"
    SEQUENCE = "sequence"
    OBJECT = "object"


class OutputStructure(str, Enum):
    TENSOR = "tensor"
    TUPLE = "tuple"
    LIST = "list"
    DICT = "dict"
    OBJECT = "object"


class EvidenceEntry(StrictModel):
    id: NonEmptyStr
    kind: EvidenceKind
    reference: NonEmptyStr
    location: NonEmptyStr | None = None
    claim: NonEmptyStr


class DimensionPolicy(StrictModel):
    dimension: DiversityDimension
    status: DimensionStatus
    rationale: NonEmptyStr
    evidence: tuple[NonEmptyStr, ...]

    @model_validator(mode="after")
    def _require_evidence(self) -> "DimensionPolicy":
        if not self.evidence:
            raise ValueError("Every dimension policy requires evidence")
        return self


class DomainSpec(StrictModel):
    kind: DomainKind
    minimum: int | float | None = None
    maximum: int | float | None = None
    choices: tuple[JsonValue, ...] | None = None
    unit: NonEmptyStr | None = None
    exclusions: tuple[JsonValue, ...] = ()

    @model_validator(mode="after")
    def _validate_domain(self) -> "DomainSpec":
        if self.kind in {DomainKind.CATEGORICAL, DomainKind.BOOLEAN}:
            if not self.choices:
                raise ValueError(f"{self.kind.value} domains require non-empty choices")
            if self.minimum is not None or self.maximum is not None:
                raise ValueError(
                    f"{self.kind.value} domains cannot define numeric bounds"
                )
        elif self.choices is None and (self.minimum is None or self.maximum is None):
            raise ValueError(
                "Numeric domains require both minimum and maximum unless choices are explicit"
            )

        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("Domain minimum cannot exceed maximum")
        if self.kind == DomainKind.INTEGER:
            for value in (self.minimum, self.maximum):
                if value is not None and not isinstance(value, int):
                    raise ValueError("Integer-domain bounds must be integers")
        return self


def _value_is_in_domain(value: JsonValue, domain: DomainSpec) -> bool:
    if domain.kind == DomainKind.INTEGER and (
        isinstance(value, bool) or not isinstance(value, int)
    ):
        return False
    if domain.kind == DomainKind.FLOAT and (
        isinstance(value, bool) or not isinstance(value, (int, float))
    ):
        return False
    if domain.kind == DomainKind.BOOLEAN and not isinstance(value, bool):
        return False
    if domain.choices is not None and value not in domain.choices:
        return False
    if domain.minimum is not None and value < domain.minimum:
        return False
    if domain.maximum is not None and value > domain.maximum:
        return False
    return value not in domain.exclusions


class ControlSpec(StrictModel):
    name: NonEmptyStr
    category: ControlCategory
    status: ControlStatus
    applies_to: tuple[NonEmptyStr, ...]
    evidence: tuple[NonEmptyStr, ...]
    domain: DomainSpec | None = None
    fixed_value: JsonValue | None = None
    nominal: JsonValue | None = None
    required_coverage: tuple[NonEmptyStr, ...] = ()
    final_required_coverage: tuple[NonEmptyStr, ...] = ()
    description: NonEmptyStr

    @model_validator(mode="after")
    def _validate_status(self) -> "ControlSpec":
        if not self.applies_to:
            raise ValueError(
                "Every control must identify at least one affected input path"
            )
        if not self.evidence:
            raise ValueError("Every control must cite at least one evidence entry")
        if self.status == ControlStatus.VARIABLE:
            if self.domain is None:
                raise ValueError("Variable controls require a domain")
            if self.nominal is None:
                raise ValueError("Variable controls require a nominal value")
            if not self.required_coverage:
                raise ValueError(
                    "Variable controls require explicit coverage requirements"
                )
            if self.fixed_value is not None:
                raise ValueError("Variable controls cannot define fixed_value")
            if not _value_is_in_domain(self.nominal, self.domain):
                raise ValueError(
                    f"Variable control {self.name!r} has nominal value "
                    f"{self.nominal!r} outside its domain"
                )
        elif self.status == ControlStatus.FIXED:
            if self.fixed_value is None:
                raise ValueError("Fixed controls require fixed_value")
            if self.required_coverage or self.final_required_coverage:
                raise ValueError("Fixed controls cannot require variable coverage")
        else:
            if (
                self.domain is not None
                or self.fixed_value is not None
                or self.required_coverage
                or self.final_required_coverage
            ):
                raise ValueError(
                    "Not-applicable controls cannot define a domain, value, or coverage"
                )
        return self


class DistributionSpec(StrictModel):
    name: NonEmptyStr
    family: NonEmptyStr
    applies_to: tuple[NonEmptyStr, ...]
    parameters: dict[NonEmptyStr, JsonValue] = Field(default_factory=dict)
    constraints: tuple[NonEmptyStr, ...] = ()
    evidence: tuple[NonEmptyStr, ...]


class InputFieldSpec(StrictModel):
    path: NonEmptyStr
    kind: InputKind
    dtypes: tuple[NonEmptyStr, ...] = ()
    shape: tuple[int | NonEmptyStr, ...] = ()
    semantics: NonEmptyStr
    controls: tuple[NonEmptyStr, ...] = ()
    evidence: tuple[NonEmptyStr, ...]
    optional: bool = False
    dynamic_shape: bool = False

    @model_validator(mode="after")
    def _validate_tensor_metadata(self) -> "InputFieldSpec":
        if self.kind == InputKind.TENSOR and (
            not self.dtypes or (not self.shape and not self.dynamic_shape)
        ):
            raise ValueError("Tensor fields require dtypes and a shape or dynamic_shape")
        if self.dynamic_shape and (self.kind != InputKind.TENSOR or self.shape):
            raise ValueError("dynamic_shape requires a tensor field with no fixed shape")
        return self


class StructuralInvariant(StrictModel):
    id: NonEmptyStr
    description: NonEmptyStr
    validator: NonEmptyStr
    evidence: tuple[NonEmptyStr, ...]


class ModelInitSpec(StrictModel):
    provider: Literal["task_function", "literal"]
    function: NonEmptyStr | None = None
    arguments: tuple[JsonValue, ...] | None = None

    @model_validator(mode="after")
    def _validate_provider(self) -> "ModelInitSpec":
        if self.provider == "task_function":
            if not self.function or self.arguments is not None:
                raise ValueError(
                    "task_function initialization requires function and forbids arguments"
                )
        elif self.arguments is None or self.function is not None:
            raise ValueError(
                "literal initialization requires arguments and forbids function"
            )
        return self


class ModelSpec(StrictModel):
    module: NonEmptyStr = "task.py"
    class_name: NonEmptyStr = "Model"
    initialization: ModelInitSpec


class GeneratorSpec(StrictModel):
    module: NonEmptyStr = "input_generator.py"
    plan_function: NonEmptyStr = "plan_case"
    generate_function: NonEmptyStr = "generate_case"
    validate_function: NonEmptyStr = "validate_case"
    version: NonEmptyStr
    settings: dict[NonEmptyStr, JsonValue] = Field(default_factory=dict)


class ParameterStateOverrideSpec(StrictModel):
    path: NonEmptyStr
    method: Literal["constant", "xavier_uniform", "uniform"]
    value: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    seed_offset: int = 0
    evidence: tuple[NonEmptyStr, ...]
    rationale: NonEmptyStr

    @model_validator(mode="after")
    def _validate_method(self) -> "ParameterStateOverrideSpec":
        if not self.evidence:
            raise ValueError("Parameter-state overrides require source evidence")
        if self.method == "constant" and self.value is None:
            raise ValueError("constant parameter-state overrides require value")
        if self.method == "xavier_uniform" and self.value is not None:
            raise ValueError("xavier_uniform parameter-state overrides forbid value")
        if self.method == "uniform":
            if self.value is not None:
                raise ValueError("uniform parameter-state overrides forbid value")
            if self.minimum is None or self.maximum is None:
                raise ValueError(
                    "uniform parameter-state overrides require minimum and maximum"
                )
            if self.minimum >= self.maximum:
                raise ValueError(
                    "uniform parameter-state override minimum must be below maximum"
                )
        elif self.minimum is not None or self.maximum is not None:
            raise ValueError(
                f"{self.method} parameter-state overrides forbid uniform bounds"
            )
        return self


class EvaluationStateSpec(StrictModel):
    initialization_method: Literal["source_implementation"]
    vary_initialization_seed: bool
    checkpoint_required: bool
    model_mode: Literal["eval"]
    forward_randomness: Literal["forbidden"]
    evidence: tuple[NonEmptyStr, ...]
    parameter_overrides: tuple[ParameterStateOverrideSpec, ...] = ()

    @model_validator(mode="after")
    def _require_evidence(self) -> "EvaluationStateSpec":
        if not self.evidence:
            raise ValueError("Evaluation state requires source evidence")
        paths = [override.path for override in self.parameter_overrides]
        if len(paths) != len(set(paths)):
            raise ValueError("Evaluation-state override paths must be unique")
        return self


class LeafToleranceOverride(StrictModel):
    atol: float = Field(ge=0.0)
    rtol: float = Field(ge=0.0)


class OutputLeafSpec(StrictModel):
    path: NonEmptyStr
    kind: Literal["tensor", "scalar"] = "tensor"
    dtype: NonEmptyStr
    dtypes: tuple[NonEmptyStr, ...] = ()
    shape: tuple[int | NonEmptyStr, ...]
    dynamic_shape: bool = False
    semantics: NonEmptyStr
    allow_nonfinite: bool = False
    atol: float | None = Field(default=None, ge=0.0)
    rtol: float | None = Field(default=None, ge=0.0)
    tolerances_by_dtype: dict[NonEmptyStr, LeafToleranceOverride] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_leaf_kind(self) -> "OutputLeafSpec":
        if self.kind == "scalar" and self.shape:
            raise ValueError("Scalar output leaves must declare an empty shape")
        if self.dynamic_shape and (self.kind != "tensor" or self.shape):
            raise ValueError("dynamic_shape requires a tensor output with no fixed shape")
        if self.dtypes and self.dtype not in self.dtypes:
            raise ValueError("The primary output dtype must be one of dtypes")
        if self.tolerances_by_dtype and (self.atol is not None or self.rtol is not None):
            raise ValueError("Use either a leaf tolerance or dtype-specific tolerances")
        unknown = set(self.tolerances_by_dtype) - set(self.dtypes or (self.dtype,))
        if unknown:
            raise ValueError(f"Tolerance override dtypes are not declared: {sorted(unknown)}")
        return self

    @model_serializer(mode="wrap")
    def _serialize_leaf(self, handler: Any) -> dict[str, Any]:
        payload = handler(self)
        if not self.tolerances_by_dtype:
            payload.pop("tolerances_by_dtype", None)
        return payload


class OutputSpec(StrictModel):
    structure: OutputStructure
    leaves: tuple[OutputLeafSpec, ...]

    @model_validator(mode="after")
    def _require_leaves(self) -> "OutputSpec":
        if not self.leaves:
            raise ValueError("Output contract must define at least one leaf")
        return self


class UnresolvedItem(StrictModel):
    id: NonEmptyStr
    issue: NonEmptyStr
    required_evidence: NonEmptyStr
    blocks_release: bool = True


class TaskContract(StrictModel):
    schema_version: Literal[1]
    task_id: NonEmptyStr
    domain: NonEmptyStr
    model: ModelSpec
    generator: GeneratorSpec
    evidence: tuple[EvidenceEntry, ...]
    dimension_policies: tuple[DimensionPolicy, ...]
    controls: tuple[ControlSpec, ...]
    distributions: tuple[DistributionSpec, ...]
    input_fields: tuple[InputFieldSpec, ...]
    structural_invariants: tuple[StructuralInvariant, ...]
    evaluation_state: EvaluationStateSpec
    output: OutputSpec
    performance_profile: Literal["standard", "heavy", "very_heavy"]
    unresolved_items: tuple[UnresolvedItem, ...] = ()

    @model_validator(mode="after")
    def _validate_references(self) -> "TaskContract":
        evidence_ids = [entry.id for entry in self.evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Evidence IDs must be unique")
        valid_evidence = set(evidence_ids)

        policy_dimensions = [policy.dimension for policy in self.dimension_policies]
        if len(policy_dimensions) != len(set(policy_dimensions)):
            raise ValueError("Diversity dimension policies must be unique")
        expected_dimensions = set(DiversityDimension)
        actual_dimensions = set(policy_dimensions)
        if actual_dimensions != expected_dimensions:
            missing = sorted(
                dimension.value for dimension in expected_dimensions - actual_dimensions
            )
            extra = sorted(
                dimension.value for dimension in actual_dimensions - expected_dimensions
            )
            raise ValueError(
                f"Diversity dimension policy set is incomplete; missing={missing}, extra={extra}"
            )

        control_names = [control.name for control in self.controls]
        if len(control_names) != len(set(control_names)):
            raise ValueError("Control names must be unique")
        valid_controls = set(control_names)

        cited_evidence: list[str] = []
        for policy in self.dimension_policies:
            cited_evidence.extend(policy.evidence)
        for control in self.controls:
            cited_evidence.extend(control.evidence)
        for distribution in self.distributions:
            cited_evidence.extend(distribution.evidence)
        for field in self.input_fields:
            cited_evidence.extend(field.evidence)
            unknown_controls = set(field.controls) - valid_controls
            if unknown_controls:
                raise ValueError(
                    f"Input field {field.path!r} references unknown controls: {sorted(unknown_controls)}"
                )
        for invariant in self.structural_invariants:
            cited_evidence.extend(invariant.evidence)
        cited_evidence.extend(self.evaluation_state.evidence)
        for override in self.evaluation_state.parameter_overrides:
            cited_evidence.extend(override.evidence)

        unknown_evidence = set(cited_evidence) - valid_evidence
        if unknown_evidence:
            raise ValueError(f"Unknown evidence references: {sorted(unknown_evidence)}")

        field_paths = [field.path for field in self.input_fields]
        if len(field_paths) != len(set(field_paths)):
            raise ValueError("Input field paths must be unique")
        return self

    def assert_release_ready(self) -> None:
        blockers = [item for item in self.unresolved_items if item.blocks_release]
        if blockers:
            blocker_ids = ", ".join(item.id for item in blockers)
            raise RuntimeError(
                f"Task contract {self.task_id} has unresolved release blockers: {blocker_ids}"
            )


class EvaluationSetPolicy(StrictModel):
    correctness_case_count: Annotated[int, Field(gt=0)]
    performance_case_count: Annotated[int, Field(ge=0)]
    feedback: Literal["detailed", "aggregate_after_completion"]
    agent_access: Literal[
        "visible_during_candidate_development",
        "host_only_after_candidate_freeze",
    ]

    @property
    def case_count(self) -> int:
        return self.correctness_case_count + self.performance_case_count


class EvaluationSetsPolicy(StrictModel):
    development: EvaluationSetPolicy
    final_evaluation: EvaluationSetPolicy

    @model_validator(mode="after")
    def _validate_set_roles(self) -> "EvaluationSetsPolicy":
        if self.development.performance_case_count != 0:
            raise ValueError(
                "Development uses correctness/debug cases only; final performance "
                "measurement belongs to final_evaluation"
            )
        if self.development.feedback != "detailed":
            raise ValueError("Development feedback must be detailed")
        if self.development.agent_access != "visible_during_candidate_development":
            raise ValueError("Development cases must be visible to the agent")
        if self.final_evaluation.performance_case_count == 0:
            raise ValueError("Final evaluation requires performance cases")
        if self.final_evaluation.feedback != "aggregate_after_completion":
            raise ValueError(
                "Final evaluation feedback must be post-completion aggregate"
            )
        if self.final_evaluation.agent_access != "host_only_after_candidate_freeze":
            raise ValueError(
                "Final-evaluation cases must remain host-only until candidate freeze"
            )
        return self


class CorrectnessPolicy(StrictModel):
    cases_per_initialization: Annotated[int, Field(gt=0)]
    require_all_cases: bool
    compare_integer_and_boolean_exactly: bool
    reject_unexpected_nonfinite: bool
    floating_point_formula: Literal[
        "abs(candidate-reference)<=atol+rtol*abs(reference)"
    ]


class ToleranceSpec(StrictModel):
    atol: float = Field(ge=0.0)
    rtol: float = Field(ge=0.0)


class GenerationPolicy(StrictModel):
    require_explicit_generator: bool
    require_explicit_seed: bool
    require_case_validation: bool
    reject_invalid_case_without_resampling: bool
    record_generator_version: bool
    record_case_id: bool
    record_seed_in_audit_log: bool


class ParameterSynchronizationPolicy(StrictModel):
    method: Literal["strict_state_dict"]
    require_exact_keys: Literal[True]
    require_exact_shapes: Literal[True]
    require_exact_dtypes: Literal[True]
    verify_exact_values_after_load: Literal[True]


class ModuleLoadingPolicy(StrictModel):
    seed_source: Literal["first_case_initialization_seed"]
    reset_rng_before_reference_import: Literal[True]
    reset_rng_before_candidate_import: Literal[True]
    model_instance_scope: Literal["per_case"]


class PerformanceProfile(StrictModel):
    warmup_runs: Annotated[int, Field(ge=0)]
    measurement_runs: Annotated[int, Field(gt=0)]


class PerformanceWindowPolicy(StrictModel):
    mode: Literal["single_forward", "adaptive_fresh_input_batch"] = "single_forward"
    calibration_warmup_runs: Annotated[int, Field(ge=0)] = 0
    calibration_measurement_runs: Annotated[int, Field(gt=0)] = 1
    calibration_forwards_per_probe: Annotated[int, Field(gt=0)] = 1
    target_duration_ms: float = Field(default=0.0, ge=0.0)
    max_forwards_per_window: Annotated[int, Field(gt=0)] = 1

    @model_validator(mode="after")
    def _validate_window_policy(self) -> "PerformanceWindowPolicy":
        if self.mode == "single_forward":
            if self.target_duration_ms != 0.0:
                raise ValueError("single_forward timing requires target_duration_ms=0")
            if self.max_forwards_per_window != 1:
                raise ValueError(
                    "single_forward timing requires max_forwards_per_window=1"
                )
            if self.calibration_forwards_per_probe != 1:
                raise ValueError(
                    "single_forward timing requires one forward per calibration probe"
                )
        elif self.target_duration_ms <= 0.0:
            raise ValueError(
                "adaptive timing windows require a positive target duration"
            )
        return self


class PerformanceReacquisitionPolicy(StrictModel):
    coefficient_of_variation_threshold: float = Field(default=1.0, gt=0.0)
    maximum_acquisitions: Annotated[int, Field(gt=0)] = 1
    release: Literal["first_stable_else_latest"] = "first_stable_else_latest"


class PerformancePolicy(StrictModel):
    case_roles: tuple[NonEmptyStr, ...]
    aggregate: Literal["geometric_mean_speedup"]
    guard_runs_per_case: Annotated[int, Field(gt=0)]
    invocation_inputs: Literal["fresh_per_forward"]
    schedule: Literal["warmups_then_seeded_scored_guard_interleaving"]
    schedule_seed_source: Literal["host_runtime_recorded"]
    scored_output_validation: Literal["structure_shape_dtype_device"]
    guard_output_validation: Literal["native_frozen_full_numerical_parity"]
    synchronization: Literal["native_device_synchronize"]
    measurement_window: PerformanceWindowPolicy = Field(
        default_factory=PerformanceWindowPolicy
    )
    paired_execution_order: Literal[
        "reference_then_candidate", "seeded_balanced_per_mode"
    ] = "reference_then_candidate"
    reacquisition: PerformanceReacquisitionPolicy = Field(
        default_factory=PerformanceReacquisitionPolicy
    )
    profiles: dict[NonEmptyStr, PerformanceProfile]

    @model_validator(mode="after")
    def _validate_roles(self) -> "PerformancePolicy":
        if not self.case_roles:
            raise ValueError("performance case_roles cannot be empty")
        if len(set(self.case_roles)) != len(self.case_roles):
            raise ValueError("performance case roles must be unique")
        return self


class CandidateLifecyclePolicy(StrictModel):
    development_workspace: Literal["task_and_development_set_only"]
    candidate_artifact: Literal[
        "task_directory_with_declared_entry_module",
        "source_directory_with_declared_entry_module",
    ]
    finalization: Literal["sha256_directory_tree_snapshot"]
    final_evaluation_runner: Literal["host_side"]
    verify_snapshot_before_and_after_evaluation: Literal[True]


class EvaluationProtocol(StrictModel):
    schema_version: Literal[3]
    protocol_id: NonEmptyStr
    evaluation_sets: EvaluationSetsPolicy
    correctness: CorrectnessPolicy
    tolerances: dict[NonEmptyStr, ToleranceSpec]
    generation: GenerationPolicy
    parameter_synchronization: ParameterSynchronizationPolicy
    module_loading: ModuleLoadingPolicy
    performance: PerformancePolicy
    candidate_lifecycle: CandidateLifecyclePolicy

    @model_validator(mode="after")
    def _validate_case_counts(self) -> "EvaluationProtocol":
        for name in EvaluationSetName:
            policy = getattr(self.evaluation_sets, name.value)
            if (
                policy.correctness_case_count
                % self.correctness.cases_per_initialization
                != 0
            ):
                raise ValueError(
                    f"{name.value} correctness_case_count must be divisible by "
                    "correctness.cases_per_initialization"
                )
        final_performance_count = (
            self.evaluation_sets.final_evaluation.performance_case_count
        )
        if len(self.performance.case_roles) != final_performance_count:
            raise ValueError(
                "performance case_roles length must equal final_evaluation "
                "performance_case_count"
            )
        return self


class CaseSpec(StrictModel):
    schema_version: Literal[2] = 2
    case_id: NonEmptyStr
    evaluation_set: EvaluationSetName
    purpose: CasePurpose
    input_seed: Annotated[int, Field(ge=0, lt=2**63)]
    init_seed: Annotated[int, Field(ge=0, lt=2**63)]
    parameters: dict[NonEmptyStr, JsonValue]
    coverage: tuple[NonEmptyStr, ...]
    role: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _validate_performance_role(self) -> "CaseSpec":
        if self.purpose == CasePurpose.PERFORMANCE and self.role is None:
            raise ValueError("Performance cases require a role")
        if self.purpose != CasePurpose.PERFORMANCE and self.role is not None:
            raise ValueError("Only performance cases may define a role")
        return self


class PlannedCaseData(StrictModel):
    parameters: dict[NonEmptyStr, JsonValue]
    coverage: tuple[NonEmptyStr, ...]
    role: NonEmptyStr | None = None


class TaskCasePlan(StrictModel):
    task_id: NonEmptyStr
    contract_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    generator_version: NonEmptyStr
    cases: tuple[CaseSpec, ...]

    @model_validator(mode="after")
    def _validate_cases(self) -> "TaskCasePlan":
        if not self.cases:
            raise ValueError("Task case plans cannot be empty")
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Case IDs must be unique within a task plan")
        evaluation_sets = {case.evaluation_set for case in self.cases}
        if len(evaluation_sets) != 1:
            raise ValueError("Each task plan must contain exactly one evaluation set")
        return self


class CasePack(StrictModel):
    schema_version: Literal[2]
    protocol_id: NonEmptyStr
    evaluation_set: EvaluationSetName
    pack_id: NonEmptyStr
    tasks: tuple[TaskCasePlan, ...]

    @model_validator(mode="after")
    def _validate_pack(self) -> "CasePack":
        task_ids = [task.task_id for task in self.tasks]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Task IDs must be unique within a case pack")
        for task in self.tasks:
            task_set = task.cases[0].evaluation_set
            if task_set != self.evaluation_set:
                raise ValueError(
                    f"Task {task.task_id} has evaluation set {task_set.value}, "
                    f"expected {self.evaluation_set.value}"
                )
        return self


class CasePackCommitment(StrictModel):
    evaluation_set: EvaluationSetName
    pack_id: NonEmptyStr
    visibility: Literal["published"]
    artifact_path: NonEmptyStr
    task_count: Annotated[int, Field(gt=0)]
    correctness_case_count_per_task: Annotated[int, Field(gt=0)]
    performance_case_count_per_task: Annotated[int, Field(ge=0)]
    total_case_count: Annotated[int, Field(gt=0)]
    file_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    canonical_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    @model_validator(mode="after")
    def _validate_commitment(self) -> "CasePackCommitment":
        cases_per_task = (
            self.correctness_case_count_per_task + self.performance_case_count_per_task
        )
        if self.total_case_count != self.task_count * cases_per_task:
            raise ValueError(
                "Case-pack total does not equal task_count * per-task case count"
            )
        return self


class CasePackManifest(StrictModel):
    schema_version: Literal[2]
    protocol_id: NonEmptyStr
    task_count: Annotated[int, Field(gt=0)]
    seed_derivation: Literal["hmac-sha256"]
    commitment_algorithm: Literal["sha256"]
    evaluation_sets_disjoint: Literal[True]
    packs: tuple[CasePackCommitment, ...]

    @model_validator(mode="after")
    def _validate_manifest(self) -> "CasePackManifest":
        evaluation_sets = [commitment.evaluation_set for commitment in self.packs]
        if len(evaluation_sets) != len(set(evaluation_sets)):
            raise ValueError("Case-pack manifest evaluation sets must be unique")
        if set(evaluation_sets) != set(EvaluationSetName):
            missing = sorted(
                item.value for item in set(EvaluationSetName) - set(evaluation_sets)
            )
            extra = sorted(
                item.value for item in set(evaluation_sets) - set(EvaluationSetName)
            )
            raise ValueError(
                "Case-pack manifest evaluation-set collection is incomplete; "
                f"missing={missing}, extra={extra}"
            )
        for commitment in self.packs:
            if commitment.task_count != self.task_count:
                raise ValueError(
                    f"Task count mismatch for {commitment.evaluation_set.value}: "
                    f"{commitment.task_count} != {self.task_count}"
                )
        return self
