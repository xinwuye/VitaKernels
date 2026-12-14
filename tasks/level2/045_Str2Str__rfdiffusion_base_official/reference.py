"""VitaKernels: Str2Str (rfdiffusion_base_official).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import dgl
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from opt_einsum import contract as einsum
from se3_transformer.model import SE3Transformer
from se3_transformer.model.fiber import Fiber


def find_breaks(ix, thresh=35):
    breaks = np.where(np.diff(ix) > thresh)[0]
    return np.array(breaks) + 1


def init_lecun_normal(module):

    def truncated_normal(uniform, mu=0.0, sigma=1.0, a=-2, b=2):
        normal = torch.distributions.normal.Normal(0, 1)
        alpha = (a - mu) / sigma
        beta = (b - mu) / sigma
        alpha_normal_cdf = normal.cdf(torch.tensor(alpha))
        p = (
            alpha_normal_cdf
            + (normal.cdf(torch.tensor(beta)) - alpha_normal_cdf) * uniform
        )
        v = torch.clamp(2 * p - 1, -1 + 1e-08, 1 - 1e-08)
        x = mu + sigma * np.sqrt(2) * torch.erfinv(v)
        x = torch.clamp(x, a, b)
        return x

    def sample_truncated_normal(shape):
        stddev = np.sqrt(1.0 / shape[-1]) / 0.8796256610342398
        return stddev * truncated_normal(torch.rand(shape))

    module.weight = torch.nn.Parameter(sample_truncated_normal(module.weight.shape))
    return module


def init_lecun_normal_param(weight):

    def truncated_normal(uniform, mu=0.0, sigma=1.0, a=-2, b=2):
        normal = torch.distributions.normal.Normal(0, 1)
        alpha = (a - mu) / sigma
        beta = (b - mu) / sigma
        alpha_normal_cdf = normal.cdf(torch.tensor(alpha))
        p = (
            alpha_normal_cdf
            + (normal.cdf(torch.tensor(beta)) - alpha_normal_cdf) * uniform
        )
        v = torch.clamp(2 * p - 1, -1 + 1e-08, 1 - 1e-08)
        x = mu + sigma * np.sqrt(2) * torch.erfinv(v)
        x = torch.clamp(x, a, b)
        return x

    def sample_truncated_normal(shape):
        stddev = np.sqrt(1.0 / shape[-1]) / 0.8796256610342398
        return stddev * truncated_normal(torch.rand(shape))

    weight = torch.nn.Parameter(sample_truncated_normal(weight.shape))
    return weight


def rbf(D):
    (D_min, D_max, D_count) = (0.0, 20.0, 36)
    D_mu = torch.linspace(D_min, D_max, D_count).to(D.device)
    D_mu = D_mu[None, :]
    D_sigma = (D_max - D_min) / D_count
    D_expand = torch.unsqueeze(D, -1)
    RBF = torch.exp(-(((D_expand - D_mu) / D_sigma) ** 2))
    return RBF


def get_seqsep(idx, cyclic=None):
    """
    Input:
        - idx: residue indices of given sequence (B,L)
    Output:
        - seqsep: sequence separation feature with sign (B, L, L, 1)
                  Sergey found that having sign in seqsep features helps a little
    """
    seqsep = idx[:, None, :] - idx[:, :, None]
    sign = torch.sign(seqsep)
    neigh = torch.abs(seqsep)
    neigh[neigh > 1] = 0.0
    neigh = sign * neigh
    breaks = find_breaks(idx.squeeze().cpu().numpy())
    chainids = np.zeros_like(idx.squeeze().cpu().numpy())
    for i, b in enumerate(breaks):
        chainids[b:] = i + 1
    chainids = torch.from_numpy(chainids).to(device=idx.device)
    if cyclic is not None:
        for chid in torch.unique(chainids):
            is_chid = chainids == chid
            cur_cyclic = cyclic * is_chid
            cur_cres = cur_cyclic.nonzero()
            if cur_cyclic.sum() >= 2:
                neigh[:, cur_cres[-1], cur_cres[0]] = 1
                neigh[:, cur_cres[0], cur_cres[-1]] = -1
    return neigh.unsqueeze(-1)


def make_full_graph(xyz, pair, idx):
    """
    Input:
        - xyz: current backbone cooordinates (B, L, 3, 3)
        - pair: pair features from Trunk (B, L, L, E)
        - idx: residue index from ground truth pdb
    Output:
        - G: defined graph
    """
    (B, L) = xyz.shape[:2]
    device = xyz.device
    sep = idx[:, None, :] - idx[:, :, None]
    (b, i, j) = torch.where(sep.abs() > 0)
    src = b * L + i
    tgt = b * L + j
    G = dgl.graph((src, tgt), num_nodes=B * L).to(device)
    G.edata["rel_pos"] = (xyz[b, j, :] - xyz[b, i, :]).detach()
    return (G, pair[b, i, j][..., None])


class SE3TransformerWrapper(nn.Module):
    """SE(3) equivariant GCN with attention"""

    def __init__(
        self,
        num_layers=2,
        num_channels=32,
        num_degrees=3,
        n_heads=4,
        div=4,
        l0_in_features=32,
        l0_out_features=32,
        l1_in_features=3,
        l1_out_features=2,
        num_edge_features=32,
    ):
        super().__init__()
        self.l1_in = l1_in_features
        fiber_edge = Fiber({0: num_edge_features})
        if l1_out_features > 0:
            if l1_in_features > 0:
                fiber_in = Fiber({0: l0_in_features, 1: l1_in_features})
                fiber_hidden = Fiber.create(num_degrees, num_channels)
                fiber_out = Fiber({0: l0_out_features, 1: l1_out_features})
            else:
                fiber_in = Fiber({0: l0_in_features})
                fiber_hidden = Fiber.create(num_degrees, num_channels)
                fiber_out = Fiber({0: l0_out_features, 1: l1_out_features})
        elif l1_in_features > 0:
            fiber_in = Fiber({0: l0_in_features, 1: l1_in_features})
            fiber_hidden = Fiber.create(num_degrees, num_channels)
            fiber_out = Fiber({0: l0_out_features})
        else:
            fiber_in = Fiber({0: l0_in_features})
            fiber_hidden = Fiber.create(num_degrees, num_channels)
            fiber_out = Fiber({0: l0_out_features})
        self.se3 = SE3Transformer(
            num_layers=num_layers,
            fiber_in=fiber_in,
            fiber_hidden=fiber_hidden,
            fiber_out=fiber_out,
            num_heads=n_heads,
            channels_div=div,
            fiber_edge=fiber_edge,
            use_layer_norm=True,
        )
        self.reset_parameter()

    def reset_parameter(self):
        for n, p in self.se3.named_parameters():
            if "bias" in n:
                nn.init.zeros_(p)
            elif len(p.shape) == 1:
                continue
            elif "radial_func" not in n:
                p = init_lecun_normal_param(p)
            elif "net.6" in n:
                nn.init.zeros_(p)
            else:
                nn.init.kaiming_normal_(p, nonlinearity="relu")
        nn.init.zeros_(self.se3.graph_modules[-1].to_kernel_self["0"])
        nn.init.zeros_(self.se3.graph_modules[-1].to_kernel_self["1"])

    def forward(self, G, type_0_features, type_1_features=None, edge_features=None):
        if self.l1_in > 0:
            node_features = {"0": type_0_features, "1": type_1_features}
        else:
            node_features = {"0": type_0_features}
        edge_features = {"0": edge_features}
        return self.se3(G, node_features, edge_features)


class SCPred(nn.Module):

    def __init__(self, d_msa=256, d_state=32, d_hidden=128, p_drop=0.15):
        super(SCPred, self).__init__()
        self.norm_s0 = nn.LayerNorm(d_msa)
        self.norm_si = nn.LayerNorm(d_state)
        self.linear_s0 = nn.Linear(d_msa, d_hidden)
        self.linear_si = nn.Linear(d_state, d_hidden)
        self.linear_1 = nn.Linear(d_hidden, d_hidden)
        self.linear_2 = nn.Linear(d_hidden, d_hidden)
        self.linear_3 = nn.Linear(d_hidden, d_hidden)
        self.linear_4 = nn.Linear(d_hidden, d_hidden)
        self.linear_out = nn.Linear(d_hidden, 20)
        self.reset_parameter()

    def reset_parameter(self):
        self.linear_s0 = init_lecun_normal(self.linear_s0)
        self.linear_si = init_lecun_normal(self.linear_si)
        self.linear_out = init_lecun_normal(self.linear_out)
        nn.init.zeros_(self.linear_s0.bias)
        nn.init.zeros_(self.linear_si.bias)
        nn.init.zeros_(self.linear_out.bias)
        nn.init.kaiming_normal_(self.linear_1.weight, nonlinearity="relu")
        nn.init.zeros_(self.linear_1.bias)
        nn.init.kaiming_normal_(self.linear_3.weight, nonlinearity="relu")
        nn.init.zeros_(self.linear_3.bias)
        nn.init.zeros_(self.linear_2.weight)
        nn.init.zeros_(self.linear_2.bias)
        nn.init.zeros_(self.linear_4.weight)
        nn.init.zeros_(self.linear_4.bias)

    def forward(self, seq, state):
        """
        Predict side-chain torsion angles along with backbone torsions
        Inputs:
            - seq: hidden embeddings corresponding to query sequence (B, L, d_msa)
            - state: state feature (output l0 feature) from previous SE3 layer (B, L, d_state)
        Outputs:
            - si: predicted torsion angles (phi, psi, omega, chi1~4 with cos/sin, Cb bend, Cb twist, CG) (B, L, 10, 2)
        """
        (B, L) = seq.shape[:2]
        seq = self.norm_s0(seq)
        state = self.norm_si(state)
        si = self.linear_s0(seq) + self.linear_si(state)
        si = si + self.linear_2(F.relu_(self.linear_1(F.relu_(si))))
        si = si + self.linear_4(F.relu_(self.linear_3(F.relu_(si))))
        si = self.linear_out(F.relu_(si))
        return si.view(B, L, 10, 2)


class Str2Str(nn.Module):

    def __init__(
        self,
        d_msa=256,
        d_pair=128,
        d_state=16,
        SE3_param={
            "l0_in_features": 32,
            "l0_out_features": 16,
            "num_edge_features": 32,
        },
        p_drop=0.1,
    ):
        super(Str2Str, self).__init__()
        self.norm_msa = nn.LayerNorm(d_msa)
        self.norm_pair = nn.LayerNorm(d_pair)
        self.norm_state = nn.LayerNorm(d_state)
        self.embed_x = nn.Linear(d_msa + d_state, SE3_param["l0_in_features"])
        self.embed_e1 = nn.Linear(d_pair, SE3_param["num_edge_features"])
        self.embed_e2 = nn.Linear(
            SE3_param["num_edge_features"] + 36 + 1, SE3_param["num_edge_features"]
        )
        self.norm_node = nn.LayerNorm(SE3_param["l0_in_features"])
        self.norm_edge1 = nn.LayerNorm(SE3_param["num_edge_features"])
        self.norm_edge2 = nn.LayerNorm(SE3_param["num_edge_features"])
        self.se3 = SE3TransformerWrapper(**SE3_param)
        self.sc_predictor = SCPred(
            d_msa=d_msa, d_state=SE3_param["l0_out_features"], p_drop=p_drop
        )
        self.reset_parameter()

    def reset_parameter(self):
        self.embed_x = init_lecun_normal(self.embed_x)
        self.embed_e1 = init_lecun_normal(self.embed_e1)
        self.embed_e2 = init_lecun_normal(self.embed_e2)
        nn.init.zeros_(self.embed_x.bias)
        nn.init.zeros_(self.embed_e1.bias)
        nn.init.zeros_(self.embed_e2.bias)

    @torch.cuda.amp.autocast(enabled=False)
    def forward(
        self,
        msa,
        pair,
        R_in,
        T_in,
        xyz,
        state,
        idx,
        motif_mask,
        cyclic_reses=None,
        top_k=0,
        eps=1e-05,
    ):
        (B, N, L) = msa.shape[:3]
        if motif_mask is None:
            motif_mask = torch.zeros(L).bool()
        node = self.norm_msa(msa[:, 0])
        pair = self.norm_pair(pair)
        state = self.norm_state(state)
        node = torch.cat((node, state), dim=-1)
        node = self.norm_node(self.embed_x(node))
        pair = self.norm_edge1(self.embed_e1(pair))
        neighbor = get_seqsep(idx, cyclic_reses)
        rbf_feat = rbf(torch.cdist(xyz[:, :, 1], xyz[:, :, 1]))
        pair = torch.cat((pair, rbf_feat, neighbor), dim=-1)
        pair = self.norm_edge2(self.embed_e2(pair))
        (G, edge_feats) = make_full_graph(xyz[:, :, 1, :], pair, idx)
        l1_feats = xyz - xyz[:, :, 1, :].unsqueeze(2)
        l1_feats = l1_feats.reshape(B * L, -1, 3)
        shift = self.se3(G, node.reshape(B * L, -1, 1), l1_feats, edge_feats)
        state = shift["0"].reshape(B, L, -1)
        offset = shift["1"].reshape(B, L, 2, 3)
        offset[:, motif_mask, ...] = 0
        delTi = offset[:, :, 0, :] / 10.0
        R = offset[:, :, 1, :] / 100.0
        Qnorm = torch.sqrt(1 + torch.sum(R * R, dim=-1))
        (qA, qB, qC, qD) = (
            1 / Qnorm,
            R[:, :, 0] / Qnorm,
            R[:, :, 1] / Qnorm,
            R[:, :, 2] / Qnorm,
        )
        delRi = torch.zeros((B, L, 3, 3), device=xyz.device)
        delRi[:, :, 0, 0] = qA * qA + qB * qB - qC * qC - qD * qD
        delRi[:, :, 0, 1] = 2 * qB * qC - 2 * qA * qD
        delRi[:, :, 0, 2] = 2 * qB * qD + 2 * qA * qC
        delRi[:, :, 1, 0] = 2 * qB * qC + 2 * qA * qD
        delRi[:, :, 1, 1] = qA * qA - qB * qB + qC * qC - qD * qD
        delRi[:, :, 1, 2] = 2 * qC * qD - 2 * qA * qB
        delRi[:, :, 2, 0] = 2 * qB * qD - 2 * qA * qC
        delRi[:, :, 2, 1] = 2 * qC * qD + 2 * qA * qB
        delRi[:, :, 2, 2] = qA * qA - qB * qB - qC * qC + qD * qD
        Ri = einsum("bnij,bnjk->bnik", delRi, R_in)
        Ti = delTi + T_in
        alpha = self.sc_predictor(msa[:, 0], state)
        return (Ri, Ti, state, alpha)


class Model(Str2Str):
    def __init__(self, d_msa, d_pair, d_state, se3_param, p_drop):
        super().__init__(d_msa, d_pair, d_state, se3_param, p_drop)
        # Restore the zeroed radial, self-interaction and torsion residual maps.
        for name, parameter in self.se3.se3.named_parameters():
            if "radial_func" in name and name.endswith("net.6.weight"):
                nn.init.xavier_uniform_(parameter)
        for parameter in self.se3.se3.graph_modules[-1].to_kernel_self.values():
            nn.init.xavier_uniform_(parameter)
        nn.init.xavier_uniform_(self.sc_predictor.linear_2.weight)
        nn.init.xavier_uniform_(self.sc_predictor.linear_4.weight)


def get_init_inputs():
    return [
        64,
        128,
        8,
        {
            "num_layers": 1,
            "num_channels": 32,
            "num_degrees": 2,
            "n_heads": 4,
            "div": 4,
            "l0_in_features": 8,
            "l0_out_features": 8,
            "l1_in_features": 3,
            "l1_out_features": 2,
            "num_edge_features": 32,
        },
        0.0,
    ]


def get_inputs():
    batch, msa_sequences, length = 1, 8, 16
    rotation = torch.eye(3).view(1, 1, 3, 3).expand(batch, length, -1, -1)
    return [
        torch.randn(batch, msa_sequences, length, 64),
        torch.randn(batch, length, length, 128),
        rotation.clone(),
        torch.randn(batch, length, 3),
        torch.randn(batch, length, 3, 3),
        torch.randn(batch, length, 8),
        torch.arange(length).unsqueeze(0),
        torch.zeros(length, dtype=torch.bool),
    ]
