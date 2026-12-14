"""Pinned native reference for 018_GINConv__molebert_gin_graphpred."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '018_GINConv__molebert_gin_graphpred'
Model = model_class('018')


def get_init_inputs():
    return [300, 300]
