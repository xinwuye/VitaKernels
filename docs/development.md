# Developing VitaKernels

- `tasks/<suite>/<task-id>/` contains the explicit `reference.py`, the
  `input_contract.yaml` and the `inputs.py` generator. A slash in the ID
  identifies a configuration within a family. IDs are stable, not display labels.
- `protocols/<suite>/` contains the evaluation protocol, extraction targets,
  and five development cases per task. Extraction URIs describe the original
  parent-model environment; they are not local files or a runnable third suite.
- `src/vitakernels/` contains the CLI, evaluation, input planning, isolated
  worker, workspace and community-reference code. `scripts/` holds host tools.
- `third_party/` contains the SE(3) dependency required by RFdiffusion.
  Keep the notices with distributed code.

## Catalog

[Catalog](../tasks/catalog.json) rows are keyed by suite and task ID. A family
is keyed by suite and family ID, not by class name. There are 33 atomic
families and 53 module families. A Level 2 task can carry multiple motifs;
they identify computational stages, not measured bottlenecks. The 32 parent
implementation keys can be shared across configurations: for example MolT5
uses the BioT5+ T5 implementation. Level 1 workload source keys are provenance
for signatures, not a second count of Level 2 parent implementations.

## Changes

Keep the constructor, forward call, initialization and input contract aligned.
The evaluator normalizes the reference and generator to `task.py` and
`input_generator.py` inside isolated workspaces. When adding a task, update
the expected count, catalog, protocol, source attribution and tests. Never
reuse a case pack with a changed contract digest. Build reviewed development
cases with `scripts/publish_case_packs.py` in a separate checkout; keep
final sets and seeds on the host. Review source pins before changing a
community reference. Run `python -m pytest -q` and test a fresh workspace.
