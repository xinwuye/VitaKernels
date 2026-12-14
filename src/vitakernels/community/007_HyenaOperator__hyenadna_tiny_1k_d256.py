"""Pinned native reference for 007_HyenaOperator__hyenadna_tiny_1k_d256."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '007_HyenaOperator__hyenadna_tiny_1k_d256'
Model = model_class('007')


def get_init_inputs():
    return [256, 1026, 2, 64, 0.0, 0.0, 5, 3, True, 10, 0.0006, 0.0, 0.0]
