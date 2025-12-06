# --- Global Imports ---
import numpy as np
import torch
from torchkbnufft import KbNufft
from ehtim.observing.obs_helpers import *
import ehtim.const_def as ehc
import torch
from torch.nn import functional as F
import numpy as np


# --- The Function ---
def torch_complex_mul(x, y):
    """Complex multiplication in pytorch."""
    xy_real = x[:, :, 0:1] * y[0:1] - x[:, :, 1::] * y[1::]
    xy_imag = x[:, :, 0:1] * y[1::] + x[:, :, 1::] * y[0:1]
    return torch.cat([xy_real, xy_imag], -2)

