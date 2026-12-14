"""Pinned native reference for 002_MambaMixer__caduceus_lm_d128_n2."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '002_MambaMixer__caduceus_lm_d128_n2'
Model = model_class('002')


def get_init_inputs():
    return [128, 16, 4, 2, 'auto', 0.001, 0.1, 0.0001, True, False]
