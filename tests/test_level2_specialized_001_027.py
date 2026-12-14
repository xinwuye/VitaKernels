from __future__ import annotations

import torch

from vitakernels.inputs.level2_specialized_001_027 import (
    generate_specialized,
    validate_specialized,
)


def _generator(seed: int = 7301) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def _activation(shape: list[object], *, stride: list[object] | None = None):
    recipe = {
        "kind": "tensor",
        "shape": shape,
        "dtype": "float32",
        "distribution": "activation",
    }
    if stride is not None:
        recipe["stride"] = stride
    return recipe


def test_t5_reused_bias_supports_decoder_and_encoder_semantics() -> None:
    common = {
        "batch_size": 2,
        "query_length": 8,
        "d_model": 16,
        "num_heads": 4,
        "input_distribution": "laplace",
        "input_scale": 2.0,
    }
    for semantics, mask_recipe in (
        (
            "strict_causal",
            {
                "kind": "tensor",
                "shape": ["$batch_size", 1, "$query_length", "$query_length"],
                "dtype": "float32",
                "distribution": "causal_additive_mask",
                "masked_value": -1.0e9,
            },
        ),
        (
            "all_valid",
            {
                "kind": "tensor",
                "shape": ["$batch_size", 1, 1, "$query_length"],
                "dtype": "float32",
                "distribution": "zeros",
            },
        ),
    ):
        dimensions = {**common, "mask_semantics": semantics}
        settings = {
            "arguments": [
                _activation(["$batch_size", "$query_length", "$d_model"]),
                mask_recipe,
                {"kind": "none"},
                {
                    "kind": "tensor",
                    "shape": [
                        "$batch_size",
                        "$num_heads",
                        "$query_length",
                        "$query_length",
                    ],
                    "dtype": "float32",
                    "distribution": "normal",
                    "scale": 0.02,
                },
            ]
        }
        inputs = generate_specialized(
            "t5_reused_position_bias",
            dimensions,
            settings,
            _generator(),
            torch.device("cpu"),
        )
        assert inputs is not None
        assert validate_specialized(
            "t5_reused_position_bias", inputs, dimensions, settings
        )


def test_dnabert_alibi_is_exact_for_non_power_of_two_head_count() -> None:
    dimensions = {
        "batch_size": 2,
        "sequence_length": 11,
        "hidden_size": 24,
        "num_heads": 3,
        "input_distribution": "uniform",
        "input_scale": 0.5,
        "mask_density": 0.25,
    }
    settings = {
        "arguments": [
            _activation(["$batch_size", "$sequence_length", "$hidden_size"]),
            {
                "kind": "tensor",
                "shape": ["$batch_size", 1, 1, "$sequence_length"],
                "dtype": "float32",
                "distribution": "right_padding_additive_mask",
                "masked_value": -10000.0,
            },
            {
                "kind": "tensor",
                "shape": [1, "$num_heads", "$sequence_length", "$sequence_length"],
                "dtype": "float32",
                "distribution": "zeros",
            },
        ]
    }
    first = generate_specialized(
        "dnabert_alibi", dimensions, settings, _generator(), "cpu"
    )
    second = generate_specialized(
        "dnabert_alibi", dimensions, settings, _generator(), "cpu"
    )
    assert first is not None and second is not None
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert torch.equal(
        torch.diagonal(first[2], dim1=-2, dim2=-1), torch.zeros(1, 3, 11)
    )
    assert validate_specialized("dnabert_alibi", first, dimensions, settings)


def test_esm_self_attention_covers_all_padding_roles_and_aliases_qkv() -> None:
    settings = {
        "arguments": [
            _activation(["$sequence_length", "$batch_size", "$embed_dim"]),
            {"kind": "none"},
            {"kind": "scalar", "value": False},
            {"kind": "scalar", "value": True},
            _activation(["$sequence_length", "$batch_size", "$embed_dim"]),
            _activation(["$sequence_length", "$batch_size", "$embed_dim"]),
        ],
        "need_head_weights": False,
        "need_weights": True,
    }
    for mode in (
        "none",
        "right_padding_12.5_percent",
        "right_padding_25_percent",
    ):
        dimensions = {
            "sequence_length": 16,
            "batch_size": 2,
            "embed_dim": 20,
            "input_distribution": "normal",
            "input_scale": 1.0,
            "padding_mode": mode,
        }
        inputs = generate_specialized(
            "esm_self_attention", dimensions, settings, _generator(), "cpu"
        )
        assert inputs is not None
        assert inputs[0] is inputs[4] is inputs[5]
        assert validate_specialized("esm_self_attention", inputs, dimensions, settings)
        copied_inputs = [*inputs]
        copied_inputs[4] = inputs[4].clone()
        copied_inputs[5] = inputs[5].clone()
        assert validate_specialized(
            "esm_self_attention", copied_inputs, dimensions, settings
        )


def test_positive_counts_have_nonzero_integer_rows_for_all_rates() -> None:
    settings = {
        "arguments": [
            {
                "kind": "tensor",
                "shape": ["$batch_size", "$input_features"],
                "dtype": "float32",
                "distribution": "poisson",
                "rate": "$count_rate",
            },
            {"kind": "none"},
        ]
    }
    for rate in (0.5, 2.0, 8.0):
        dimensions = {
            "batch_size": 8,
            "input_features": 5,
            "count_rate": rate,
        }
        inputs = generate_specialized(
            "positive_count_matrix", dimensions, settings, _generator(), "cpu"
        )
        assert inputs is not None
        assert bool((inputs[0].sum(dim=1) > 0).all())
        assert validate_specialized(
            "positive_count_matrix", inputs, dimensions, settings
        )


def test_linked_pool_generators_enforce_lengths_and_source_stride() -> None:
    softmax_dimensions = {
        "batch_size": 2,
        "channels": 6,
        "sequence_length": 12,
        "pooled_length": 6,
        "pool_size": 2,
        "input_distribution": "uniform",
        "input_scale": 1.0,
    }
    softmax_settings = {
        "arguments": [_activation(["$batch_size", "$channels", "$sequence_length"])]
    }
    softmax_inputs = generate_specialized(
        "softmax_pool_linked_length",
        softmax_dimensions,
        softmax_settings,
        _generator(),
        "cpu",
    )
    assert softmax_inputs is not None
    assert softmax_inputs[0].is_contiguous()
    assert validate_specialized(
        "softmax_pool_linked_length",
        softmax_inputs,
        softmax_dimensions,
        softmax_settings,
    )

    pair_dimensions = {
        "batch_size": 2,
        "sequence_length": 16,
        "pooled_length": 4,
        "d_model": 12,
        "pool_size": 4,
        "input_distribution": "normal",
        "input_scale": 0.5,
    }
    pair_settings = {
        "arguments": [
            _activation(
                ["$batch_size", "$sequence_length", "$d_model"],
                stride=["sequence_length*d_model", 1, "sequence_length"],
            )
        ]
    }
    pair_inputs = generate_specialized(
        "sequence_to_pair_linked_pool",
        pair_dimensions,
        pair_settings,
        _generator(),
        "cpu",
    )
    assert pair_inputs is not None
    assert pair_inputs[0].stride() == (192, 1, 16)
    assert validate_specialized(
        "sequence_to_pair_linked_pool",
        pair_inputs,
        pair_dimensions,
        pair_settings,
    )


def test_graph_specializations_cover_all_topologies_and_field_domains() -> None:
    graph_common = {
        "node_count": 8,
        "edge_count": 12,
        "input_distribution": "laplace",
        "input_scale": 1.0,
    }
    signed_settings = {
        "arguments": [
            _activation(["$node_count", "$latent_dim"]),
            {"kind": "edge_index"},
            {
                "kind": "tensor",
                "shape": ["$edge_count"],
                "dtype": "float32",
                "distribution": "bernoulli",
                "probability": 0.5,
            },
        ]
    }
    molebert_settings = {
        "arguments": [
            _activation(["$node_count", "$input_width"]),
            {"kind": "edge_index"},
            {
                "kind": "tensor",
                "shape": ["$edge_count", 2],
                "dtype": "int64",
                "distribution": "randint",
            },
        ]
    }
    for topology in ("bidirectional_chain", "offset_cycle", "random"):
        signed_dimensions = {
            **graph_common,
            "latent_dim": 5,
            "graph_topology": topology,
        }
        signed = generate_specialized(
            "signed_graph_edges",
            signed_dimensions,
            signed_settings,
            _generator(),
            "cpu",
        )
        assert signed is not None
        assert set(signed[2].tolist()) <= {-1.0, 1.0}
        assert validate_specialized(
            "signed_graph_edges", signed, signed_dimensions, signed_settings
        )

        molebert_dimensions = {
            **graph_common,
            "input_width": 7,
            "edge_attribute_width": 2,
            "bond_type_count": 6,
            "bond_direction_count": 3,
            "graph_topology": topology,
        }
        molebert = generate_specialized(
            "molebert_edge_attributes",
            molebert_dimensions,
            molebert_settings,
            _generator(),
            "cpu",
        )
        assert molebert is not None
        assert int(molebert[2][:, 0].max()) < 6
        assert int(molebert[2][:, 1].max()) < 3
        assert validate_specialized(
            "molebert_edge_attributes",
            molebert,
            molebert_dimensions,
            molebert_settings,
        )


def test_scmvp_decoder_generates_simplex_and_finite_log_libraries() -> None:
    dimensions = {
        "batch_size": 7,
        "latent_dim": 5,
        "category_width": 1,
        "cluster_count": 4,
        "input_distribution": "uniform",
        "input_scale": 2.0,
    }
    settings = {
        "arguments": [
            _activation(["$batch_size", "$latent_dim"]),
            _activation(["$batch_size", "$latent_dim"]),
            {
                "kind": "tensor",
                "shape": ["$batch_size", 1],
                "dtype": "int64",
                "distribution": "zeros",
            },
            {
                "kind": "tensor",
                "shape": ["$batch_size", "$cluster_count"],
                "dtype": "float32",
                "distribution": "positive",
            },
            {
                "kind": "tensor",
                "shape": ["$batch_size", 1],
                "dtype": "float32",
                "distribution": "normal",
                "scale": 0.5,
            },
            {
                "kind": "tensor",
                "shape": ["$batch_size", 1],
                "dtype": "float32",
                "distribution": "normal",
                "scale": 0.5,
            },
        ]
    }
    inputs = generate_specialized(
        "scmvp_decoder", dimensions, settings, _generator(), "cpu"
    )
    assert inputs is not None
    assert torch.allclose(inputs[3].sum(dim=1), torch.ones(7))
    assert validate_specialized("scmvp_decoder", inputs, dimensions, settings)


def test_unsupported_kind_falls_through_without_consuming_generator() -> None:
    generator = _generator()
    state = generator.get_state().clone()
    assert generate_specialized("declarative", {}, [], generator, "cpu") is None
    assert torch.equal(generator.get_state(), state)
    assert validate_specialized("declarative", [], {}, {}) is None


def test_specialized_validators_reject_semantic_corruption() -> None:
    dimensions = {
        "batch_size": 1,
        "sequence_length": 8,
        "hidden_size": 12,
        "num_heads": 3,
        "input_distribution": "normal",
        "input_scale": 1.0,
        "mask_density": 0.25,
    }
    settings = {
        "arguments": [
            _activation(["$batch_size", "$sequence_length", "$hidden_size"]),
            {
                "kind": "tensor",
                "shape": ["$batch_size", 1, 1, "$sequence_length"],
                "dtype": "float32",
                "distribution": "right_padding_additive_mask",
                "masked_value": -10000.0,
            },
            {
                "kind": "tensor",
                "shape": [1, "$num_heads", "$sequence_length", "$sequence_length"],
                "dtype": "float32",
                "distribution": "zeros",
            },
        ]
    }
    inputs = generate_specialized(
        "dnabert_alibi", dimensions, settings, _generator(), "cpu"
    )
    assert inputs is not None
    inputs[2] = inputs[2].clone()
    inputs[2][0, 0, 0, 1] += 1.0
    try:
        validate_specialized("dnabert_alibi", inputs, dimensions, settings)
    except ValueError as error:
        assert "ALiBi" in str(error)
    else:
        raise AssertionError("Corrupted ALiBi unexpectedly passed validation")
