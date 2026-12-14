"""Explicit scope and source pins for the community-reference comparison."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = ROOT.parents[2]
FAMILIES = {
    "002": ("MambaMixer", "Caduceus"),
    "003": ("BertSelfAttention", "DNABERT-2"),
    "007": ("HyenaOperator", "HyenaDNA"),
    "014": ("MultiheadAttention", "Enformer"),
    "016": ("TripletTransformer", "KPGT"),
    "017": ("HGTConv", "MarsGT"),
    "018": ("GINConv", "Mole-BERT"),
    "020": ("GCNConv", "scPROTEIN"),
    "021": ("TransformerConv", "SiGra"),
    "023": ("SoftmaxPooling1D", "Enformer"),
}

SOURCE_URLS = {
    "mamba/mamba_simple.py": "https://raw.githubusercontent.com/state-spaces/mamba/34076d664838588a3c97727b263478ab9f621a07/mamba_ssm/modules/mamba_simple.py",
    "mamba/selective_scan_interface.py": "https://raw.githubusercontent.com/state-spaces/mamba/34076d664838588a3c97727b263478ab9f621a07/mamba_ssm/ops/selective_scan_interface.py",
    "hyenadna/standalone_hyenadna.py": "https://raw.githubusercontent.com/HazyResearch/hyena-dna/d553021b483b82980aa4b868b37ec2d4332e198a/standalone_hyenadna.py",
    "marsgt/conv.py": "https://raw.githubusercontent.com/OSU-BMBL/marsgt/e3ce66839d570fb2cc41b44c35b037c1e4042d08/MarsGT/conv.py",
    "molebert/model.py": "https://raw.githubusercontent.com/junxia97/Mole-BERT/2feff8a33e3634b66b7408e2e2780fc9d960909f/model.py",
    "kpgt/light.py": "https://raw.githubusercontent.com/lihan97/KPGT/47dc1646c70b2138a157de481d24a1ac35d174cd/src/model/light.py",
    "pyg/gcn_conv.py": "https://raw.githubusercontent.com/pyg-team/pytorch_geometric/2.5.3/torch_geometric/nn/conv/gcn_conv.py",
    "pyg/transformer_conv.py": "https://raw.githubusercontent.com/pyg-team/pytorch_geometric/2.5.3/torch_geometric/nn/conv/transformer_conv.py",
    **{
        "dnabert2/" + name: "https://huggingface.co/zhihan1996/DNABERT-2-117M/resolve/7bce263b15377fc15361f52cfab88f8b586abda0/" + name
        for name in ("bert_layers.py", "bert_padding.py", "flash_attn_triton.py", "configuration_bert.py", "config.json")
    },
}
ENFORMER_WHEEL_URL = "https://files.pythonhosted.org/packages/df/b3/a1591eeeb2d09845ad28e313d6fd04c73437333b5b71a9b49e96465eea97/enformer_pytorch-0.8.12-py3-none-any.whl"
ENFORMER_WHEEL_SHA256 = "6d939dc58ca301b546c2036f053e8f047edd4a75fb4053ea9645c92cc445aea1"
DEPENDENCIES = {"torch": "2.3.1", "torch-geometric": "2.5.3", "dgl": "2.3.0+cu121", "mamba-ssm": "1.2.0.post1", "causal-conv1d": "1.2.0.post2"}


def selected_tasks(repository_root=REPOSITORY_ROOT):
    task_root = Path(repository_root) / "tasks/level2"
    tasks = {
        path.relative_to(task_root).parent.as_posix(): path
        for path in sorted(task_root.rglob("reference.py"))
        if path.name != "__init__.py" and path.relative_to(task_root).parts[0][:3] in FAMILIES
    }
    if len(tasks) != 17:
        raise ValueError(f"Expected exactly 17 community-comparison configurations, found {len(tasks)}")
    return tasks
