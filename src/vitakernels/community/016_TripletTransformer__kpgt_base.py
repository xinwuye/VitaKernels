"""Pinned native reference for 016_TripletTransformer__kpgt_base."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '016_TripletTransformer__kpgt_base'
Model = model_class('016')


def get_init_inputs():
    return [768, 12, 5, 12, 2, 0.0, 0.0, torch.nn.GELU(approximate='none')]
