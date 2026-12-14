"""Pinned native reference for 003_BertSelfAttention__dnabert2_117m."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '003_BertSelfAttention__dnabert2_117m'
Model = model_class('003')


def get_init_inputs():
    return [768, 12]
