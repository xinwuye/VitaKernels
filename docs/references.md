# Performance reference policy

The [source lock](../src/vitakernels/community/sources.lock.json) identifies
the 17 exact task IDs and source hashes. The default policy uses Caduceus
MambaMixer, DNABERT-2 BertSelfAttention, HyenaDNA HyenaOperator, Enformer
MultiheadAttention and SoftmaxPooling1D (two configurations), KPGT
TripletTransformer, MarsGT HGTConv, Mole-BERT GINConv, scPROTEIN GCNConv
and SiGra TransformerConv (seven configurations).

Use the Linux CUDA environment in the [README](../README.md). For Caduceus,
also install causal-conv1d 1.2.0.post2 and mamba-ssm 1.2.0.post1 against
that environment; see the [build pins](../src/vitakernels/community/native_build_sources.lock.json).
The preparation command verifies downloaded sources. It does not install
compiled extensions or grant redistribution rights. The MarsGT and Mole-BERT
downloads are separate from the standalone adaptations of 017 and 018.

The candidate always sees the explicit model's initialization, state and input
interface. A timing adapter loads that exact state, checks the mapping and
prepares any native input representation before the measured window. Calibration
and scoring use the same timing reference. Inspect `timing_reference` in the
final report for the policy and backend.

DNABERT-2 uses its upstream PyTorch fallback, not a successful Triton run.
The paper retained graph-reference validation waivers on MarsGT HGTConv and
scPROTEIN GCNConv. Reports mark that provenance but new runs **do not** waive
local guards. A rejected comparison is not a valid speedup. Fresh local case
packs, paired timing and the standalone adaptations differ from the original
reference-only campaign; neither its timing values nor correctness verdicts
are included here.
