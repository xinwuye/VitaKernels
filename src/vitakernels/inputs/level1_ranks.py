"""Input-rank domains for Level-1 rules, shared by planner and materializer."""

RANK_OPTIONS = {
    "005_SumReduction": (3, 4),
    "006_GELU__none": (1, 2, 3, 4),
    "006_GELU__tanh": (1, 2, 3, 4),
    "007_Exp": (1, 2, 3, 4),
    "008_MeanReduction": (3, 4),
    "009_BatchNorm": (2, 3),
    "010_SiLU": (1, 2, 3, 4),
    "013_MaxReduction__value": (1, 2, 3),
    "013_MaxReduction__value_index": (2, 3),
    "014_LinalgVectorNorm": (2, 3),
    "018_LayerNorm": (2, 3, 4),
    "019_Softmax": (3, 4),
    "022_FFTRealToComplex": (2, 3),
    "023_Sqrt": (1, 2, 3, 4),
    "024_Rsqrt": (1, 2, 3, 4),
    "025_Cos": (1, 2, 3, 4),
    "026_Sin": (1, 2, 3, 4),
    "027_Log": (1, 2, 3, 4),
    "028_Reciprocal": (1, 2, 3, 4),
    "029_ArgmaxReduction": (2, 3),
    "030_AmaxReduction": (2, 3),
    "031_FFTComplexToReal": (2, 3),
}


def rank_options(task_id: str) -> tuple[int, ...]:
    return RANK_OPTIONS.get(task_id, ())
