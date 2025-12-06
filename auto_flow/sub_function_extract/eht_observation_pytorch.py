# --- Global Imports ---
import numpy as np
import torch
from torchkbnufft import KbNufft
from ehtim.observing.obs_helpers import *
import ehtim.const_def as ehc
import torch
from torch.nn import functional as F
import numpy as np


# --- Helper Functions ---
def torch_complex_mul(x, y):
    """Complex multiplication in pytorch."""
    xy_real = x[:, :, 0:1] * y[0:1] - x[:, :, 1::] * y[1::]
    xy_imag = x[:, :, 0:1] * y[1::] + x[:, :, 1::] * y[0:1]
    return torch.cat([xy_real, xy_imag], -2)



# --- The Function ---
def eht_observation_pytorch(npix, nufft_ob, dft_mat, ktraj_vis, pulsefac_vis_torch, cphase_ind_list, cphase_sign_list, camp_ind_list, device, ttype='nfft'):
    """Create EHT observation function for PyTorch."""
    eps = 1e-16
    nufft_ob = nufft_ob.to(device=device)
    ktraj_vis = ktraj_vis.to(device=device)
    pulsefac_vis_torch = pulsefac_vis_torch.to(device=device)

    cphase_ind1 = cphase_ind_list[0].to(device=device)
    cphase_ind2 = cphase_ind_list[1].to(device=device)
    cphase_ind3 = cphase_ind_list[2].to(device=device)

    cphase_sign1 = cphase_sign_list[0].to(device=device)
    cphase_sign2 = cphase_sign_list[1].to(device=device)
    cphase_sign3 = cphase_sign_list[2].to(device=device)

    camp_ind1 = camp_ind_list[0].to(device=device)
    camp_ind2 = camp_ind_list[1].to(device=device)
    camp_ind3 = camp_ind_list[2].to(device=device)
    camp_ind4 = camp_ind_list[3].to(device=device)

    if ttype == 'direct':
        F = dft_mat.to(device=device)

    def func(x):
        if ttype == 'direct':
            x = torch.reshape(x, (-1, npix * npix)).type(torch.float32).to(device=device)
            vis_torch = torch_complex_matmul(x, F)
        elif ttype == 'nfft':
            x = torch.reshape(x, (-1, npix, npix)).type(torch.float32).to(device=device).unsqueeze(1)
            x = torch.cat([x, torch.zeros_like(x)], 1)
            x = x.unsqueeze(0)
            x_complex = torch.complex(x[:, :, 0, :, :], x[:, :, 1, :, :])
            kdata = nufft_ob(x_complex, ktraj_vis)
            kdata = torch.view_as_real(kdata).permute(0, 1, 3, 2)
            vis_torch = torch_complex_mul(kdata, pulsefac_vis_torch).squeeze(0)
        vis_amp = torch.sqrt((vis_torch[:, 0, :]) ** 2 + (vis_torch[:, 1, :]) ** 2 + eps)

        vis1_torch = torch.index_select(vis_torch, -1, cphase_ind1)
        vis2_torch = torch.index_select(vis_torch, -1, cphase_ind2)
        vis3_torch = torch.index_select(vis_torch, -1, cphase_ind3)

        ang1 = torch.atan2(vis1_torch[:, 1, :], vis1_torch[:, 0, :])
        ang2 = torch.atan2(vis2_torch[:, 1, :], vis2_torch[:, 0, :])
        ang3 = torch.atan2(vis3_torch[:, 1, :], vis3_torch[:, 0, :])
        cphase = (cphase_sign1 * ang1 + cphase_sign2 * ang2 + cphase_sign3 * ang3) * 180 / np.pi

        vis12_torch = torch.index_select(vis_torch, -1, camp_ind1)
        vis12_amp = torch.sqrt((vis12_torch[:, 0, :]) ** 2 + (vis12_torch[:, 1, :]) ** 2 + eps)
        vis34_torch = torch.index_select(vis_torch, -1, camp_ind2)
        vis34_amp = torch.sqrt((vis34_torch[:, 0, :]) ** 2 + (vis34_torch[:, 1, :]) ** 2 + eps)
        vis14_torch = torch.index_select(vis_torch, -1, camp_ind3)
        vis14_amp = torch.sqrt((vis14_torch[:, 0, :]) ** 2 + (vis14_torch[:, 1, :]) ** 2 + eps)
        vis23_torch = torch.index_select(vis_torch, -1, camp_ind4)
        vis23_amp = torch.sqrt((vis23_torch[:, 0, :]) ** 2 + (vis23_torch[:, 1, :]) ** 2 + eps)

        logcamp = torch.log(vis12_amp) + torch.log(vis34_amp) - torch.log(vis14_amp) - torch.log(vis23_amp)

        return vis_torch, vis_amp, cphase, logcamp

    return func

