# Third-party sources and modifications

The [MIT license](LICENSE) applies to original VitaKernels contributions.
It does not replace the licenses of third-party code or grant rights to
external downloads. Retain the applicable notices with copies and adaptations.
[File inventory](LICENSES/manifest.json) records sources and SHA-256 digests.

* The harness includes KernelBench-derived code: [original MIT notice](LICENSES/KernelBench.txt).
* [Level 1](protocols/level1/source_targets.json) uses operator
  signatures, not copies of all parent repositories. Source keys in the V
  headers identify workloads, not licenses for the models, weights or data.
* [Level 2](protocols/level2/source_targets.json) preserves
  historical parity-target paths. The table below identifies the sources for
  the **distributed implementation**. These can differ from the model that
  supplied its configuration. Extracted modules were modified to run as
  standalone PyTorch workloads with task-specific initialization, input
  generation and a common Model interface. Checkpoints and training pipelines
  are not distributed.
* External packages in the requirements files are installed separately. This
  inventory does not relicense them. Native downloads are separate from the
  standalone tasks; see below.

## Level 2

A row covers all configurations of the listed three-digit family IDs.
The license of a configuration source does not override a file-specific notice.

| Family | Workload key | Implementation or configuration source | Notices |
| --- | --- | --- | --- |
| 001 | `biot5_plus_base` | [BioT5](https://github.com/QizhiPei/BioT5/tree/cf65ae6dff63fdea8883dd17d46728a61bba386c) | [MIT](LICENSES/biot5_plus_base.txt); [molt5_small BSD-3-Clause](LICENSES/molt5_small.txt) |
| 002 | `caduceus_lm_d128_n2` | [caduceus](https://github.com/kuleshov-group/caduceus/tree/0060a6d8079b6a040fc55d505e15972a327b70a6) | [Apache-2.0](LICENSES/caduceus_lm_d128_n2.txt); [mamba Apache-2.0](LICENSES/mamba.txt) |
| 003 | `dnabert2_117m` | [DNABERT_2](https://github.com/MAGICS-LAB/DNABERT_2/tree/f25bed9ee20db966dff39e5c1571249d04e36404) | [Apache-2.0](LICENSES/dnabert2_117m.txt) |
| 004 | `esm2_t6_8m` | [esm](https://github.com/facebookresearch/esm/tree/2b369911bb5b4b0dda914521b9475cad1656b2ac) | [MIT](LICENSES/esm2_t6_8m.txt) |
| 005, 006, 010 | `evo1_8k_base_official` | [evo](https://github.com/evo-design/evo/tree/6856bba48bd0b212fb10919bdafc34795338e154) | [Apache-2.0](LICENSES/evo1_8k_base_official.txt); [stripedhyena Apache-2.0](LICENSES/stripedhyena.txt); [flash_attention BSD-3-Clause](LICENSES/flash_attention.txt) |
| 007 | `hyenadna_tiny_1k_d256` | [hyena-dna](https://github.com/HazyResearch/hyena-dna/tree/d553021b483b82980aa4b868b37ec2d4332e198a) | [Apache-2.0](LICENSES/hyenadna_tiny_1k_d256.txt) |
| 008 | `progen2_small` | [progen](https://github.com/salesforce/progen/tree/9b4d4fb5ec19c9e55c4bb06305c0e613e46c1cf5) | [BSD-3-Clause](LICENSES/progen2_small.txt) |
| 009 | `scfoundation_mae_autobin` | [scFoundation](https://github.com/biomap-research/scFoundation/tree/397631c495eddf9ad6644fc00c6ea8139e651245) | [Apache-2.0](LICENSES/scfoundation_mae_autobin.txt) |
| 011, 012, 022 | `alphagenome_pytorch_community` | [alphagenome-pytorch](https://github.com/genomicsxai/alphagenome-pytorch/tree/70ed1e28f25775eb4808fb3c1389695bd3bd3ad3) | [Apache-2.0](LICENSES/alphagenome_port.txt); [alphagenome_pytorch_community Apache-2.0](LICENSES/alphagenome_pytorch_community.txt) |
| 013 | `drugban_vanilla` | [DrugBAN](https://github.com/peizhenbai/DrugBAN/tree/9923f8c99959e00263103ff9ac61ba0eaccc8e02) | [MIT](LICENSES/drugban_vanilla.txt) |
| 014, 023 | `enformer_official` | [deepmind-research](https://github.com/google-deepmind/deepmind-research/tree/f5de0ede8430809180254ee957abf36ed62579ef) | [Apache-2.0](LICENSES/enformer_official.txt) |
| 015 | `isoformer_official` | [ESM source](https://huggingface.co/InstaDeepAI/isoformer/blob/afac2a386c8f2241faf8fad3c5971a9307c13775/modeling_esm.py) | [Apache-2.0](LICENSES/transformers.txt) |
| 016 | `kpgt_base` | [KPGT](https://github.com/lihan97/KPGT/tree/47dc1646c70b2138a157de481d24a1ac35d174cd) | [Apache-2.0](LICENSES/kpgt_base.txt) |
| 017 | `marsgt_hgt` | [pyHGT](https://github.com/acbull/pyHGT/tree/85eaccd482bc1d1af56c2de297b6e3a88b96d5cd) | [MIT](LICENSES/pyhgt.txt) |
| 018 | `molebert_gin_graphpred` | [pretrain-gnns](https://github.com/snap-stanford/pretrain-gnns/tree/8b20528a83b8869ce16451305b32c827258d19a3) | [MIT](LICENSES/pretrain_gnns.txt) |
| 019 | `scmvp_multiview_attention` | [scMVP](https://github.com/bm2-lab/scMVP/tree/9db000194d6f4adff3f94cc9f4640473f09e1298) | [MIT](LICENSES/scmvp_multiview_attention.txt) |
| 020 | `scprotein_stage2_gcn` | [scPROTEIN](https://github.com/TencentAILabHealthcare/scPROTEIN/tree/571cb88c2ee6e859f6df008ae24044010f7d34cd) | [Apache-2.0](LICENSES/scprotein_stage2_gcn.txt); [pytorch_geometric MIT](LICENSES/pytorch_geometric.txt) |
| 021 | `sigra_transimg` | [SiGra](https://github.com/QSong-github/SiGra/tree/4786b2e4e33cb2b2436145e0ca23c9255ad2611e) | [MIT](LICENSES/sigra_transimg.txt); [pytorch_geometric MIT](LICENSES/pytorch_geometric.txt) |
| 024, 025, 026, 027 | `glue_scglue_default` | [GLUE](https://github.com/gao-lab/GLUE/tree/5a30146c6148a52210f547c9e9c330ecfbdf1090) | [MIT](LICENSES/glue_scglue_default.txt) |
| 028, 029, 030 | `scbutterfly_b_rna_atac` | [scButterfly](https://github.com/BioX-NKU/scButterfly/tree/eb31e04bb8c4abdf85c4cbecd044fcd359105caa) | [MIT](LICENSES/scbutterfly_b_rna_atac.txt) |
| 031 | `scgpt_finetune_integration` | [scGPT](https://github.com/bowang-lab/scGPT/tree/cebd6fae655b9c585a4807daa3ac31bb764f06b4) | [MIT](LICENSES/scgpt_finetune_integration.txt) |
| 032 | `alphafold3_pytorch_reference` | [alphafold3-pytorch](https://github.com/lucidrains/alphafold3-pytorch/tree/1fd83f319b58a0bd78507f16e9cb75943655770f) | [MIT](LICENSES/alphafold3_pytorch_reference.txt) |
| 033 | `boltz1_full_official` | [boltz](https://github.com/jwohlwend/boltz/tree/b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc) | [MIT](LICENSES/boltz1_full_official.txt); [alphafold3_pytorch_reference MIT](LICENSES/alphafold3_pytorch_reference.txt) |
| 034 | `diffdock_v1_1_score_official` | [DiffDock](https://github.com/gcorso/DiffDock/tree/85c49b60d3e0b0182a59ee43a34a6d7036981284) | [MIT](LICENSES/diffdock_v1_1_score_official.txt) |
| 035, 036 | `mace_multireference_official` | [mace](https://github.com/ACEsuit/mace/tree/4d2da09413ac1407f37cdbb6b81fa28e4c15655e) | [MIT](LICENSES/mace_multireference_official.txt) |
| 037, 038 | `openfold_model_1` | [openfold](https://github.com/aqlaboratory/openfold/tree/be2ec1841f16c966c65ae0e7599ebbadc725757d) | [Apache-2.0](LICENSES/openfold_model_1.txt) |
| 039, 040, 041, 042 | `pocket2mol_vn_official` | [Pocket2Mol](https://github.com/pengxingang/Pocket2Mol/tree/836a0c4ce487297ad24bc54ac2ebd163de13242c) | [MIT](LICENSES/pocket2mol_vn_official.txt) |
| 043, 044 | `proteinmpnn_v_48_020` | [ProteinMPNN](https://github.com/dauparas/ProteinMPNN/tree/8907e6671bfbfc92303b5f79c4b5e6ce47cdef57) | [MIT](LICENSES/proteinmpnn_v_48_020.txt) |
| 045, 046, 047, 048 | `rfdiffusion_base_official` | [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion/tree/2d0c003df46b9db41d119321f15403dec3716cd9) | [BSD (upstream text)](LICENSES/rfdiffusion_base_official.txt); [se3_pytorch MIT](LICENSES/se3_pytorch.txt); [se3_public MIT](LICENSES/se3_public.txt) |
| 049, 050 | `rhodesign_ss_official` | [RhoDesign](https://github.com/ml4bio/RhoDesign/tree/70b34f28ae8bb28afd46fc311988ea81dd509af1) | [MIT](LICENSES/rhodesign_ss_official.txt); [graph_design MIT](LICENSES/graph_design.txt); [gvp MIT](LICENSES/gvp.txt) |
| 051 | `rhofold_plus_official` | [RhoFold](https://github.com/ml4bio/RhoFold/tree/6bdfbda720184409eb682ce08c05d258162ddc48) | [Apache-2.0](LICENSES/rhofold_plus_official.txt) |
| 052, 053 | `torchmd_net_et_qm9` | [torchmd-net](https://github.com/torchmd/torchmd-net/tree/2a2c913352a8b5fd297a33dd0ec35c4d69fb1eea) | [MIT](LICENSES/torchmd_net_et_qm9.txt) |

## Source boundaries

* **001:** the BioT5 and MolT5 configurations share a T5-style reference.
* **003 and 015:** retain the notices in the task headers. The DNABERT-2
  [model code](https://huggingface.co/zhihan1996/DNABERT-2-117M/blob/7bce263b15377fc15361f52cfab88f8b586abda0/bert_layers.py)
  has an Apache-2.0 file header. For IsoFormer the license evidence is the
  ESM code header at the pinned revision, not the model card. The Transformers
  license copy provides the Apache terms, not a claim of an exact Transformers
  revision match or permission to redistribute model weights.
* **005, 006, 010:** Evo uses StripedHyena 0.2.2. The rotary adaptation in
  005 cites [FlashAttention](https://github.com/Dao-AILab/flash-attention/blob/43ceab630bc6c27712428da5a33fc9cb5c369d91/flash_attn/layers/rotary.py);
  retain [AUTHORS](LICENSES/flash_attention.AUTHORS.txt).
* **011, 012, 022 and 032:** use the linked community PyTorch ports,
  not the official JAX implementations.
* **017:** [MarsGT](https://github.com/OSU-BMBL/marsgt/tree/e3ce66839d570fb2cc41b44c35b037c1e4042d08) supplies the task configuration.
  The tensor implementation adapts [pyHGT's HGTConv](https://github.com/acbull/pyHGT/blob/85eaccd482bc1d1af56c2de297b6e3a88b96d5cd/pyHGT/conv.py)
  without temporal encoding or PyG propagation. It uses typed projections,
  per-destination attention and dense aggregation. The [MarsGT wheel](https://pypi.org/project/MarsGT/0.2.1/)
  classifies the package as MIT but includes no license text. This is not
  relied on as a redistribution grant for the later implementation.
* **018:** [Mole-BERT](https://github.com/junxia97/Mole-BERT/tree/2feff8a33e3634b66b7408e2e2780fc9d960909f) supplies the task configuration.
  The reference uses [Stanford's GINConv](https://github.com/snap-stanford/pretrain-gnns/blob/8b20528a83b8869ce16451305b32c827258d19a3/chem/model.py)
  with explicit output width, loop attributes and dense destination reduction
  instead of PyG propagation. No license is inferred for Mole-BERT-specific
  code from the earlier MIT code. The original third-party files for 017
  and 018 are not shipped.
* **045-048:** RFdiffusion and its SE(3) dependency have separate notices.
  Retain the [SE(3) license](third_party/rfdiffusion_se3_transformer/LICENSE),
  [NOTICE](third_party/rfdiffusion_se3_transformer/NOTICE) and [provenance](third_party/rfdiffusion_se3_transformer/PROVENANCE.md).
  The two SE(3) credits are taken from that NOTICE; their links identify
  license evidence, not inferred extraction commits. The same distinction
  applies to the additional graph-design and GVP credits for 049-050.

## Optional native references

The [source lock](src/vitakernels/community/sources.lock.json) lists the
individual external files, URLs and checksums. The [build lock](src/vitakernels/community/native_build_sources.lock.json)
identifies separately installed CUDA dependencies. Source snapshots are not
bundled. Check the upstream terms before obtaining or redistributing them,
especially the MarsGT and Mole-BERT files. Additional credits:
[Enformer PyTorch](LICENSES/enformer_pytorch.txt), [Mamba](LICENSES/mamba.txt),
[PyG](LICENSES/pytorch_geometric.txt), [causal-conv1d](LICENSES/causal_conv1d.txt)
and [its AUTHORS](LICENSES/causal_conv1d.AUTHORS.txt).

## Additional model sources

These are configuration or corpus references, not an inventory of included
packages. Links point to the recorded revisions. A repository's terms may have
limitations or cover only some artifacts. In particular, no permission to
redistribute data, checkpoints or source is inferred from a model name.

| Model key | Source | Upstream terms or notice |
| --- | --- | --- |
| `borzoi_micro` | [borzoi](https://github.com/calico/borzoi/tree/5c9358222b5026abb733ed5fb84f3f6c77239b37) | [LICENSE](https://github.com/calico/borzoi/blob/5c9358222b5026abb733ed5fb84f3f6c77239b37/LICENSE) |
| `deepseed_cgan_ecoli_mpra_3_laco` | [deepseed](https://github.com/WangLabTHU/deepseed/tree/aed1fe686669c5a08dc110e40198ce088d6a18f5) | [LICENSE](https://github.com/WangLabTHU/deepseed/blob/aed1fe686669c5a08dc110e40198ce088d6a18f5/LICENSE) |
| `esm3_sm_open_v1` | [esm](https://github.com/evolutionaryscale/esm/tree/82ee35553d39169d678f784c8d3f8712ffd7d2c4) | [LICENSE.md](https://github.com/evolutionaryscale/esm/blob/82ee35553d39169d678f784c8d3f8712ffd7d2c4/LICENSE.md); [THIRD_PARTY_NOTICE.md](https://github.com/evolutionaryscale/esm/blob/82ee35553d39169d678f784c8d3f8712ffd7d2c4/THIRD_PARTY_NOTICE.md) |
| `evo2_1b_8k_official` | [evo2](https://github.com/ArcInstitute/evo2/tree/53f195997257c56c00e5ef8d33a54f5baad143a6) | [LICENSE](https://github.com/ArcInstitute/evo2/blob/53f195997257c56c00e5ef8d33a54f5baad143a6/LICENSE); [NOTICE](https://github.com/ArcInstitute/evo2/blob/53f195997257c56c00e5ef8d33a54f5baad143a6/NOTICE) |
| `geneformer_v1_10m` | [geneformer](https://github.com/jkobject/geneformer/tree/873a2fd68c515086deced7045e056cb43e70457d) | No root license identified |
| `generna_medium_pretraining` | [GenerRNA](https://github.com/pfnet-research/GenerRNA/tree/f0a4ebd5fdf1d97d8114aa3671b559c4d7b770d2) | [LICENSE](https://github.com/pfnet-research/GenerRNA/blob/f0a4ebd5fdf1d97d8114aa3671b559c4d7b770d2/LICENSE) |
| `gp_molformer_uniq` | [gp-molformer](https://github.com/IBM/gp-molformer/tree/4f14ed19bdeee2195b9e779d2af4ff335497a3d8) | [LICENSE](https://github.com/IBM/gp-molformer/blob/4f14ed19bdeee2195b9e779d2af4ff335497a3d8/LICENSE) |
| `lucaone_gplm` | [LucaOne](https://github.com/LucaOne/LucaOne/tree/c2826544a3bbf3a3140b0cdadda783cda6198fb6) | [LICENSE](https://github.com/LucaOne/LucaOne/blob/c2826544a3bbf3a3140b0cdadda783cda6198fb6/LICENSE); [NOTICE](https://github.com/LucaOne/LucaOne/blob/c2826544a3bbf3a3140b0cdadda783cda6198fb6/NOTICE) |
| `molformer_pubchem_light` | [molformer](https://github.com/IBM/molformer/tree/3b9ac434db387fadf2cf99b99def654cbf193841) | [LICENSE](https://github.com/IBM/molformer/blob/3b9ac434db387fadf2cf99b99def654cbf193841/LICENSE) |
| `molgpt_moses_unconditional` | [molgpt](https://github.com/devalab/molgpt/tree/72ff33ae747c0a4908b822732019a66e965a595a) | [LICENSE](https://github.com/devalab/molgpt/blob/72ff33ae747c0a4908b822732019a66e965a595a/LICENSE) |
| `molt5_small` | [MolT5](https://github.com/blender-nlp/MolT5/tree/754f9bffa4a638e2f1386d0ca19b5c3ed0a5b4aa) | [BSD-3-Clause](LICENSES/molt5_small.txt) |
| `msa_transformer_t12_100m` | [esm](https://github.com/facebookresearch/esm/tree/2b369911bb5b4b0dda914521b9475cad1656b2ac) | [LICENSE](https://github.com/facebookresearch/esm/blob/2b369911bb5b4b0dda914521b9475cad1656b2ac/LICENSE) |
| `nicheformer_pretrain` | [nicheformer](https://github.com/theislab/nicheformer/tree/485cadbc5caa15119adfd54228f8a8af835fcabc) | [LICENSE](https://github.com/theislab/nicheformer/blob/485cadbc5caa15119adfd54228f8a8af835fcabc/LICENSE) |
| `nucleotide_transformer_v2_50m` | [nucleotide-transformer](https://github.com/instadeepai/nucleotide-transformer/tree/2dc37b86e16a6970fbc731751f7719d9f676f7f9) | [LICENSE.md](https://github.com/instadeepai/nucleotide-transformer/blob/2dc37b86e16a6970fbc731751f7719d9f676f7f9/LICENSE.md) |
| `ontoprotein_protbert_mlm` | [OntoProtein](https://github.com/zjunlp/OntoProtein/tree/b86d89a9721e9a26c509600cc69e2b0156330365) | [LICENSE](https://github.com/zjunlp/OntoProtein/blob/b86d89a9721e9a26c509600cc69e2b0156330365/LICENSE) |
| `rfamgen_rf00234_cmvae` | [rfamgen](https://github.com/Shunsuke-1994/rfamgen/tree/de3dcb53f2390fe7bbd4799baf7c943c944f67e9) | [LICENSE](https://github.com/Shunsuke-1994/rfamgen/blob/de3dcb53f2390fe7bbd4799baf7c943c944f67e9/LICENSE) |
| `rinalmo_micro` | [RiNALMo](https://github.com/lbcb-sci/RiNALMo/tree/2c2c5c14a5ae609d8c560a5d9ca32e51e0288955) | [LICENSE](https://github.com/lbcb-sci/RiNALMo/blob/2c2c5c14a5ae609d8c560a5d9ca32e51e0288955/LICENSE) |
| `rna_fm_t12` | [RNA-FM](https://github.com/ml4bio/RNA-FM/tree/348951516e0963d22bbb33b3c9fc18c89081d38e) | [LICENSE](https://github.com/ml4bio/RNA-FM/blob/348951516e0963d22bbb33b3c9fc18c89081d38e/LICENSE) |
| `rna_msm_t10` | [RNA-MSM](https://github.com/yikunpku/RNA-MSM/tree/faadd57559c1c146effbfd84a7628cd2042d5ede) | [LICENSE](https://github.com/yikunpku/RNA-MSM/blob/faadd57559c1c146effbfd84a7628cd2042d5ede/LICENSE) |
| `splicebert_510nt` | [SpliceBERT](https://github.com/chenkenbio/SpliceBERT/tree/dc1d8781f6f167c70421c3f8b809772637031d98) | [LICENSE](https://github.com/chenkenbio/SpliceBERT/blob/dc1d8781f6f167c70421c3f8b809772637031d98/LICENSE) |
| `uce_4layer` | [UCE](https://github.com/snap-stanford/UCE/tree/8ead6e07af0c80f75653598138bb704e865b45c8) | [LICENSE](https://github.com/snap-stanford/UCE/blob/8ead6e07af0c80f75653598138bb704e865b45c8/LICENSE) |
| `unimol_molecule_base` | [Uni-Mol](https://github.com/dptech-corp/Uni-Mol/tree/90f52c41299a1a582da0f9765e9f87aa21faa16a) | [LICENSE](https://github.com/dptech-corp/Uni-Mol/blob/90f52c41299a1a582da0f9765e9f87aa21faa16a/LICENSE) |
