"""Pinned native reference for 014_MultiheadAttention__enformer_official."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '014_MultiheadAttention__enformer_official'
Model = model_class('014')


def get_init_inputs():
    return [1536, 8]
