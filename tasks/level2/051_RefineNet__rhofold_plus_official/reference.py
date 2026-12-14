"""VitaKernels: RefineNet (rhofold_plus_official).

Adapted for standalone evaluation with the VitaKernels input contract.
See THIRD_PARTY.md for sources, modifications and applicable notices.
"""

import torch
from einops import rearrange


class RNAAlphabet:
    """Minimal RNA alphabet state used by RefineNet initialization."""

    def __init__(self):
        prepend_toks = ["<cls>", "<pad>", "<eos>", "<unk>"]
        standard_toks = ["A", "U", "G", "C", "-"]
        append_toks = ["<mask>"]
        self.all_toks = prepend_toks + standard_toks
        for index in range((8 - (len(self.all_toks) % 8)) % 8):
            self.all_toks.append(f"<null_{index + 1}>")
        self.all_toks.extend(append_toks)
        self.padding_idx = self.all_toks.index("<pad>")

    def __len__(self):
        return len(self.all_toks)

    @classmethod
    def from_architecture(cls, name):
        if name not in ("RNA MSA Transformer", "rna_msa_transformer", "RNA"):
            raise ValueError("Unknown architecture selected")
        return cls()


class RefineNet(torch.nn.Module):
    def __init__(self, dim=64, is_pos_emb=True, n_layer=4, enable=True, **kwargs):
        super().__init__()

        self.is_pos_emb = is_pos_emb
        self.alphabet = RNAAlphabet.from_architecture("RNA")
        self.embed_tokens = torch.nn.Embedding(len(self.alphabet), dim)
        self.enable = enable

        if self.is_pos_emb:
            self.embed_positions = PosEmbedding(
                4096, dim, self.alphabet.padding_idx
            )

        self.refine_layer0 = ResEGNN(corrections=n_layer, dims_in=dim)
        self.refine_layer1 = ResEGNN(corrections=n_layer, dims_in=dim)
        self.refine_layer2 = ResEGNN(corrections=n_layer, dims_in=dim)
        self.refine_layer3 = ResEGNN(corrections=n_layer, dims_in=dim)

    def forward(self, tokens, cords):
        if not self.enable:
            return cords

        tokens = tokens[:, 0, :]
        tokens = tokens.unsqueeze(-1).repeat(1, 1, 23)
        b, l, n = tokens.shape
        cords = cords.reshape([b, l, n, 3])

        fea = self.embed_tokens(tokens)

        b, l, n, _ = fea.shape

        if self.is_pos_emb:
            fea += self.embed_positions(tokens.reshape(b * l, n)).view(fea.size())

        out = self.refine_layer0(
            fea.reshape([b * l, n, -1]),
            cords.reshape([b * l, n, -1]),
            is_fea=True,
        )
        fea, cords = out[-1]

        fea = fea.reshape([b, l, n, -1]).transpose(1, 2)
        cords = cords.reshape([b, l, n, -1]).transpose(1, 2)

        out = self.refine_layer1(
            fea.reshape([b * n, l, -1]),
            cords.reshape([b * n, l, -1]),
            is_fea=True,
        )
        fea, cords = out[-1]

        fea = fea.reshape([b, n, l, -1]).transpose(1, 2)
        cords = cords.reshape([b, n, l, -1]).transpose(1, 2)

        out = self.refine_layer2(
            fea.reshape([b * l, n, -1]),
            cords.reshape([b * l, n, -1]),
            is_fea=True,
        )
        fea, cords = out[-1]

        fea = fea.reshape([b, l, n, -1]).transpose(1, 2)
        cords = cords.reshape([b, l, n, -1]).transpose(1, 2)

        out = self.refine_layer3(
            fea.reshape([b * n, l, -1]),
            cords.reshape([b * n, l, -1]),
            is_fea=True,
        )
        fea, cords = out[-1]

        cords = cords.reshape([b, n, l, -1]).transpose(1, 2)
        cords = cords.reshape([b, l * n, 3])
        return cords


class Swish_(torch.nn.Module):
    def forward(self, x):
        return x * x.sigmoid()


SiLU = torch.nn.SiLU if hasattr(torch.nn, "SiLU") else Swish_


class CoorsNorm(torch.nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.fn = torch.nn.LayerNorm(1)

    def forward(self, coors):
        norm = coors.norm(dim=-1, keepdim=True)
        normed_coors = coors / norm.clamp(min=self.eps)
        phase = self.fn(norm)
        return phase * normed_coors


class EGNN(torch.nn.Module):
    def __init__(self, dim, m_dim=32):
        super().__init__()
        edge_input_dim = (dim * 2) + 1

        self.edge_mlp = torch.nn.Sequential(
            torch.nn.Linear(edge_input_dim, edge_input_dim * 2),
            SiLU(),
            torch.nn.Linear(edge_input_dim * 2, m_dim),
            SiLU(),
        )

        self.coors_norm = CoorsNorm()

        self.node_mlp = torch.nn.Sequential(
            torch.nn.Linear(dim + m_dim, dim * 2),
            SiLU(),
            torch.nn.Linear(dim * 2, dim),
        )

        self.coors_mlp = torch.nn.Sequential(
            torch.nn.Linear(m_dim, m_dim * 4),
            SiLU(),
            torch.nn.Linear(m_dim * 4, 1),
        )

    def forward(self, feats, coors):
        rel_coors = rearrange(coors, "b i d -> b i () d") - rearrange(
            coors, "b j d -> b () j d"
        )
        rel_dist = (rel_coors**2).sum(dim=-1, keepdim=True)

        feats_j = rearrange(feats, "b j d -> b () j d")
        feats_i = rearrange(feats, "b i d -> b i () d")
        feats_i, feats_j = torch.broadcast_tensors(feats_i, feats_j)

        edge_input = torch.cat((feats_i, feats_j, rel_dist), dim=-1)
        m_ij = self.edge_mlp(edge_input)

        coor_weights = self.coors_mlp(m_ij)
        coor_weights = rearrange(coor_weights, "b i j () -> b i j")

        rel_coors = self.coors_norm(rel_coors)
        scale_factor = 1 / 50.0
        coors_out = (
            torch.einsum(
                "b i j, b i j c -> b i c", coor_weights * scale_factor, rel_coors
            )
            + coors
        )

        m_i = m_ij.sum(dim=-2)
        node_mlp_input = torch.cat((feats, m_i), dim=-1)
        node_out = self.node_mlp(node_mlp_input) + feats
        return node_out, coors_out


class ResEGNN(torch.nn.Module):
    def __init__(self, corrections=4, dims_in=41, **kwargs):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [EGNN(dim=dims_in, **kwargs) for _ in range(corrections)]
        )

    def forward(self, amino, geom, is_fea=False, keep_last_cords=None):
        output = []
        for layer in self.layers:
            geom_init = geom
            amino, geom = layer(amino, geom)
            if keep_last_cords is not None:
                geom[:, -keep_last_cords:] = geom_init[:, -keep_last_cords:]
            output.append([amino, geom])

        return output if is_fea else geom


class PosEmbedding(torch.nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        if padding_idx is not None:
            num_embeddings_ = num_embeddings + padding_idx + 1
        else:
            num_embeddings_ = num_embeddings
        super().__init__(num_embeddings_, embedding_dim, padding_idx)


class Model(RefineNet):
    def __init__(self, dim, is_pos_emb, n_layer, enable):
        super().__init__(
            dim=dim,
            is_pos_emb=is_pos_emb,
            n_layer=n_layer,
            enable=enable,
        )
        with torch.no_grad():
            for stage in range(4):
                refine_layer = getattr(self, f"refine_layer{stage}")
                for layer in refine_layer.layers:
                    layer.coors_norm.fn.bias.uniform_(0.00015, 0.00045)


def get_init_inputs():
    return [64, True, 4, True]


def get_inputs():
    batch_size = 1
    msa_depth = 128
    seq_len = 32
    tokens = torch.randint(0, 9, (batch_size, msa_depth, seq_len))
    cords = torch.randn(batch_size, seq_len * 23, 3)
    return [tokens, cords]
