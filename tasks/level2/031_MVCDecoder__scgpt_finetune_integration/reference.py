"""VitaKernels: MVCDecoder (scgpt_finetune_integration).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch


import torch.nn as nn


class MVCDecoder(nn.Module):
    def __init__(
        self,
        d_model,
        arch_style="inner product",
        query_activation=nn.Sigmoid,
        explicit_zero_prob=False,
        use_batch_labels=False,
    ):
        super().__init__()
        d_in = d_model * 2 if use_batch_labels else d_model
        if arch_style not in ["inner product", "inner product, detach"]:
            raise ValueError("This task uses scGPT's official inner-product MVC decoder")
        self.gene2query = nn.Linear(d_model, d_model)
        self.query_activation = query_activation()
        self.W = nn.Linear(d_model, d_in, bias=False)
        self.arch_style = arch_style
        self.do_detach = arch_style.endswith("detach")
        self.explicit_zero_prob = explicit_zero_prob
        if explicit_zero_prob:
            self.W_zero_logit = nn.Linear(d_model, d_in)

    def forward(self, cell_emb, gene_embs):
        gene_embs = gene_embs.detach() if self.do_detach else gene_embs
        query_vecs = self.query_activation(self.gene2query(gene_embs))
        cell_emb = cell_emb.unsqueeze(2)
        pred_value = torch.bmm(self.W(query_vecs), cell_emb).squeeze(2)
        if not self.explicit_zero_prob:
            return {"pred": pred_value}
        zero_logits = torch.bmm(self.W_zero_logit(query_vecs), cell_emb).squeeze(2)
        return {"pred": pred_value, "zero_probs": torch.sigmoid(zero_logits)}

import argparse
import functools
import torch


class _Config(dict):
    def __getattr__(self, name):
        return self.get(name)

def _make_tensor(shape, dtype, stride, name):
    if not shape:
        storage_size = 1
    else:
        storage_size = 1 + sum((size - 1) * step for size, step in zip(shape, stride))
    if "edge_index" in name and len(shape) == 2 and shape[0] == 2:
        storage = torch.zeros(storage_size, dtype=dtype)
        result = torch.as_strided(storage, size=shape, stride=stride)
        result[0].zero_()
        result[1].fill_(1)
        return result
    if dtype == torch.bool:
        storage = torch.zeros(storage_size, dtype=dtype)
    elif dtype.is_floating_point or dtype.is_complex:
        storage = torch.randn(storage_size, dtype=dtype)
    else:
        storage = torch.zeros(storage_size, dtype=dtype)
    return torch.as_strided(storage, size=shape, stride=stride)

class Model(MVCDecoder):
    def __init__(self, d_model, arch_style, query_activation, explicit_zero_prob, use_batch_labels):
        super().__init__(d_model=d_model, arch_style=arch_style, query_activation=query_activation, explicit_zero_prob=explicit_zero_prob, use_batch_labels=use_batch_labels)
    def forward(self, cell_emb, gene_embs):
        return super().forward(cell_emb, gene_embs)


def get_init_inputs():
    return [128, 'inner product', nn.Sigmoid, True, True]


def get_inputs():
    return [_make_tensor([2, 256], torch.float32, [256, 1], 'cell_emb'), _make_tensor([2, 128, 128], torch.float32, [16384, 128, 1], 'gene_embs')]
