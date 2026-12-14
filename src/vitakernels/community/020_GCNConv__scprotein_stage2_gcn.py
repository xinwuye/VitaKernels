"""Pinned native reference for 020_GCNConv__scprotein_stage2_gcn."""

import torch

from vitakernels.community.models import model_class

TASK_ID = '020_GCNConv__scprotein_stage2_gcn'
Model = model_class('020')


def get_init_inputs():
    return [3042, 800]
