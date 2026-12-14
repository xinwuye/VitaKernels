"""Pinned native reference for 023_SoftmaxPooling1D__enformer_official/01_length196608."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '023_SoftmaxPooling1D__enformer_official/01_length196608'
Model = model_class('023')


def get_init_inputs():
    return [768, 2, 2.0]
