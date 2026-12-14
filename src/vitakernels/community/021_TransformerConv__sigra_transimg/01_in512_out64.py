"""Pinned native reference for 021_TransformerConv__sigra_transimg/01_in512_out64."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '021_TransformerConv__sigra_transimg/01_in512_out64'
Model = model_class('021')


def get_init_inputs():
    return [512, 64]
