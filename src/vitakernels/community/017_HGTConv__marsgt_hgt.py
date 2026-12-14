"""Pinned native reference for 017_HGTConv__marsgt_hgt."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '017_HGTConv__marsgt_hgt'
Model = model_class('017')


def get_init_inputs():
    return [64, 64, 3, 2, 4, 0.0, True]
