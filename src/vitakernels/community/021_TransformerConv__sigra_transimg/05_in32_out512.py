"""Pinned native reference for 021_TransformerConv__sigra_transimg/05_in32_out512."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '021_TransformerConv__sigra_transimg/05_in32_out512'
Model = model_class('021')


def get_init_inputs():
    return [32, 512]
