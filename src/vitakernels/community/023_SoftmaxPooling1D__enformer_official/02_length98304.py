"""Pinned native reference for 023_SoftmaxPooling1D__enformer_official/02_length98304."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '023_SoftmaxPooling1D__enformer_official/02_length98304'
Model = model_class('023')


def get_init_inputs():
    return [768, 2, 2.0]
