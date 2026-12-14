"""Pinned native reference for 021_TransformerConv__sigra_transimg/03_in64_out512."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '021_TransformerConv__sigra_transimg/03_in64_out512'
Model = model_class('021')


def get_init_inputs():
    return [64, 512]
