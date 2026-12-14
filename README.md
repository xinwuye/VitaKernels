# VitaKernels

**VitaKernels: Unlocking Hidden Speedups in Scientific AI via Agentic GPU Kernel Optimization**

VitaKernels provides PyTorch reference workloads, input contracts and a harness
for checking and timing your own GPU implementations. The benchmark is derived
from 54 scientific AI models. A task is a particular configuration, not a family.

| Suite | Unit | Families | Tasks | References |
| --- | --- | ---: | ---: | --- |
| Level 1 | Atomic operation | 33 | 36 | [Sources](tasks/level1) |
| Level 2 | Module | 53 | 72 | [Sources](tasks/level2) |

See the [task catalog](tasks/catalog.json) for stable IDs, configurations,
source models, and overlapping computational motifs. The [developer guide](docs/development.md)
explains the layout and how to add a workload.

This source checkout is self-contained for the benchmark harness. It does not
include historical agent submissions, experiment outputs, analysis, cluster
scripts, full parent models or the authors' final evaluation sets. See
[third-party provenance and release review](THIRD_PARTY.md).

This source distribution has its own task hashes and development manifests.
In particular, the 017 and 018 tensor references are adaptations of the
MIT-licensed pyHGT and pretrain-gnns implementations. The task IDs preserve
the workload configurations, not identity with historical source files or
timings. Do not pair this revision with case manifests from an older checkout.
Include the applicable notices when redistributing any part of this tree.

## Environment

Run from this repository root. No scheduler or service credentials are required. For the GPU environment use Linux x86-64, Python 3.10,
an NVIDIA GPU (reference target: H100), the CUDA 12.1 toolkit including nvcc,
a compatible driver, a C++17 compiler, Ninja, and bubblewrap (`bwrap`) with
user namespaces enabled. Use a dedicated environment outside the source tree.

```sh
python3.10 -m venv ../vk-env
. ../vk-env/bin/activate
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements/base.txt
python -m pip install --no-deps -r requirements/cuda121.txt
python -m pip install --no-build-isolation flash-attn==2.5.9.post1
python -m pip install --no-deps -e .
vitakernels list --suite level1
vitakernels list --suite level2
```

The checkout also works with `python scripts/vk.py` instead of `vitakernels`.
For a wheel install, run `vitakernels init DIR` once and use
`python DIR/scripts/vk.py` so case packs live outside site-packages.

## Run a task

Prepare evaluation cases **once on the evaluator host** for each suite you use.
Each command creates a fresh local final set and manifest under
`protocols/<suite>/case_packs/`, verifies separation from
development cases and refuses to overwrite existing data. Keep both files
private and reuse them for fair comparisons. A new checkout generates a
different set. Never give the host checkout to an agent.

```sh
vitakernels prepare --suite level1
vitakernels verify --suite level1
vitakernels prepare --suite level2
vitakernels verify --suite level2
```

Create a development workspace in a **new** directory. Retain the printed
`workspace_manifest_sha256` separately on the host.

```sh
vitakernels workspace --suite level1 --task-id 007_Exp --output-dir ../exp-work
```

Only share the workspace with the implementer. Edit
`../exp-work/candidate/candidate.py` to expose `ModelNew` with the same
constructor and forward interface as `Model`. For a smoke test you can append
`class ModelNew(Model): pass` to the existing scaffold. Keep the other
workspace files intact.

```sh
python ../exp-work/evaluate_development.py --device cuda:0
```

Back on the evaluator host, set `WORKSPACE_SHA` to the digest retained at
creation. Freeze into a **new** snapshot directory and evaluate the snapshot:

```sh
vitakernels freeze --suite level1 --task-id 007_Exp \
  --workspace ../exp-work --workspace-manifest-sha256 "${WORKSPACE_SHA:?set the original digest}" \
  --snapshot-dir ../exp-frozen
vitakernels evaluate --suite level1 --task-id 007_Exp \
  --candidate-snapshot ../exp-frozen --evaluation-set final_evaluation --device cuda:0
```

Use a task ID printed by `list` verbatim, including any configuration suffix
after the slash. Each task has five development cases, 40 final correctness
cases and three performance cases. See the [Level 1](protocols/level1/evaluation_protocol.yaml)
and [Level 2](protocols/level2/evaluation_protocol.yaml) protocols.
Record the revision, case manifest, candidate digest, hardware and environment
with each run.

## Performance references

Correctness and agent development always use the supplied explicit PyTorch
implementation. The default final timing policy, `--reference paper`, uses
community implementations on 17 Level 2 tasks from 10 families. The 55 other
Level 2 tasks and all 36 Level 1 tasks retain their supplied reference.
For an explicit-PyTorch comparison on all tasks use `--reference explicit`.
These are new local measurements, not a replay of the paper's results.

For the 17 covered tasks, review [source terms](THIRD_PARTY.md) and
[dependencies and validation](docs/references.md) before running
`vitakernels community` on the host. Missing or modified dependencies do not
trigger an automatic switch to a different reference.

## Development

Run `python -m pytest -q` for regression tests. A CPU development check of
the trusted example is possible using `--device cpu`; it is **not** a GPU
measurement or a security boundary. Use only trusted code for CPU tests.
Run untrusted submissions on isolated disposable workers without secrets, not
on a personal workstation. Linux CUDA evaluation requires the worker sandbox.


## License

Original VitaKernels contributions are [MIT licensed](LICENSE).
[Third-party terms and attribution](THIRD_PARTY.md) apply separately.
