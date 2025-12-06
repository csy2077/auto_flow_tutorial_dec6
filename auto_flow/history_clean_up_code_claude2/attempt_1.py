import os
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as functional

torch.set_default_dtype(torch.float32)
import torch.optim as optim
import pickle
import math
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from torchkbnufft import KbNufft
import ehtim as eh

from ehtim.observing.obs_helpers import *
import ehtim.const_def as ehc
from scipy.ndimage import gaussian_filter
import skimage.transform
import csv
import sys
import datetime
import warnings
import copy

import gc
import astropy.io
import torch
from torch import nn
from torch.nn import functional as F
from math import log, pi, exp
import numpy as np
from scipy import linalg as la
from scipy.ndimage import zoom

import argparse

###############################################################################
# Helper Functions
###############################################################################

def get_rmse_numpy(ground_truth, computed_result):
    """Compute RMSE between ground truth and computed result."""
    diff = ground_truth - computed_result
    squared_diff = np.square(diff)
    mean_squared_error = np.mean(squared_diff)
    return np.sqrt(mean_squared_error)


def torch_complex_mul(x, y):
    """Complex multiplication in pytorch."""
    xy_real = x[:, :, 0:1] * y[0:1] - x[:, :, 1::] * y[1::]
    xy_imag = x[:, :, 0:1] * y[1::] + x[:, :, 1::] * y[0:1]
    return torch.cat([xy_real, xy_imag], -2)


def Order_inverse(order):
    """Compute inverse permutation order."""
    order_inv = []
    for k in range(len(order)):
        for i in range(len(order)):
            if order[i] == k:
                order_inv.append(i)
    return np.array(order_inv)


###############################################################################
# Loss Functions for Interferometry Imaging
###############################################################################

def Loss_angle_diff(sigma, device):
    """Closure phase difference loss."""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        angle_true = y_true * np.pi / 180
        angle_pred = y_pred * np.pi / 180
        return 2.0 * torch.mean((1 - torch.cos(angle_true - angle_pred)) / (sigma * np.pi / 180) ** 2, 1)
    return func


def Loss_logca_diff(sigma, device):
    """Log closure amp difference loss (computed based on closure amp and its std)."""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean((y_true / sigma) ** 2 * (torch.log(y_true) - torch.log(y_pred)) ** 2, 1)
    return func


def Loss_logca_diff2(sigma, device):
    """Log closure amp difference loss (computed based on log closure amp and its std)."""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean((y_true - y_pred) ** 2 / (sigma) ** 2, 1)
    return func


def Loss_vis_diff(sigma, device):
    """Visibility difference loss."""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean(((y_true[0] - y_pred[:, 0]) ** 2 + (y_true[1] - y_pred[:, 1]) ** 2) / (sigma) ** 2, 1)
    return func


def Loss_logamp_diff(sigma, device):
    """Log amp difference loss."""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean((y_true) ** 2 / (sigma) ** 2 * (torch.log(y_true) - torch.log(y_pred)) ** 2, 1)
    return func


def Loss_visamp_diff(sigma, device):
    """Visibility amplitude difference loss."""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean((y_true - y_pred) ** 2 / (sigma) ** 2, 1)
    return func


def Loss_l1(y_pred):
    """Image prior - sparsity loss."""
    return torch.mean(torch.abs(y_pred), (-1, -2))


def Loss_TSV(y_pred):
    """Image prior - total squared variation loss."""
    return torch.mean((y_pred[:, 1::, :] - y_pred[:, 0:-1, :]) ** 2, (-1, -2)) + \
           torch.mean((y_pred[:, :, 1::] - y_pred[:, :, 0:-1]) ** 2, (-1, -2))


def Loss_TV(y_pred):
    """Image prior - total variation loss."""
    return torch.mean(torch.abs(y_pred[:, 1::, :] - y_pred[:, 0:-1, :]), (-1, -2)) + \
           torch.mean(torch.abs(y_pred[:, :, 1::] - y_pred[:, :, 0:-1]), (-1, -2))


def Loss_flux(flux):
    """Image prior - flux loss."""
    def func(y_pred):
        return (torch.sum(y_pred, (-1, -2)) - flux) ** 2
    return func


def Loss_center(device, center=15.5, dim=32):
    """Image prior - centering loss."""
    X = np.concatenate([np.arange(dim).reshape((1, dim))] * dim, 0)
    Y = np.concatenate([np.arange(dim).reshape((dim, 1))] * dim, 1)
    X = torch.Tensor(X).type(torch.float32).to(device=device)
    Y = torch.Tensor(Y).type(torch.float32).to(device=device)
    def func(y_pred):
        y_pred_flux = torch.mean(y_pred, (-1, -2))
        xc_pred_norm = torch.mean(y_pred * X, (-1, -2)) / y_pred_flux
        yc_pred_norm = torch.mean(y_pred * Y, (-1, -2)) / y_pred_flux
        loss = 0.5 * ((xc_pred_norm - center) ** 2 + (yc_pred_norm - center) ** 2)
        return loss
    return func


def Loss_cross_entropy(y_true, y_pred):
    """Image prior - cross entropy loss (measuring difference between recon and reference images)."""
    loss = torch.mean(y_pred * (torch.log(y_pred + 1e-12) - torch.log(y_true + 1e-12)), (-1, -2))
    return loss


###############################################################################
# Neural Network Modules for RealNVP
###############################################################################

class ActNorm(nn.Module):
    def __init__(self, logdet=True):
        super().__init__()
        self.loc = nn.Parameter(torch.zeros(1, ))
        self.log_scale_inv = nn.Parameter(torch.zeros(1, ))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))
        self.logdet = logdet

    def initialize(self, input, inv_init=False):
        with torch.no_grad():
            mean = input.mean().reshape((1, ))
            std = input.std().reshape((1, ))
            if inv_init:
                self.loc.data.copy_(torch.zeros_like(mean))
                self.log_scale_inv.data.copy_(torch.zeros_like(std))
            else:
                self.loc.data.copy_(-mean)
                self.log_scale_inv.data.copy_(torch.log(std + 1e-6))

    def forward(self, input):
        _, in_dim = input.shape
        if self.initialized.item() == 0:
            self.initialize(input)
            self.initialized.fill_(1)
        scale_inv = torch.exp(self.log_scale_inv)
        log_abs = -self.log_scale_inv
        logdet = in_dim * torch.sum(log_abs)
        if self.logdet:
            return (1.0 / scale_inv) * (input + self.loc), logdet
        else:
            return (1.0 / scale_inv) * (input + self.loc)

    def reverse(self, output):
        _, in_dim = output.shape
        if self.initialized.item() == 0:
            self.initialize(output, inv_init=True)
            self.initialized.fill_(1)
        scale_inv = torch.exp(self.log_scale_inv)
        log_abs = -self.log_scale_inv
        logdet = -in_dim * torch.sum(log_abs)
        if self.logdet:
            return output * scale_inv - self.loc, logdet
        else:
            return output * scale_inv - self.loc


class ZeroFC(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.fc.weight.data.zero_()
        self.fc.bias.data.zero_()
        self.scale = nn.Parameter(torch.zeros(out_dim, ))

    def forward(self, input):
        out = self.fc(input)
        out = out * torch.exp(self.scale * 3)
        return out


class AffineCoupling(nn.Module):
    def __init__(self, ndim, seqfrac=4, affine=True, batch_norm=True):
        super().__init__()
        self.affine = affine
        self.batch_norm = batch_norm
        if batch_norm:
            self.net = nn.Sequential(
                nn.Linear(ndim - ndim // 2, int(ndim / (2 * seqfrac))),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                nn.BatchNorm1d(int(ndim / (2 * seqfrac)), eps=1e-2, affine=True),
                nn.Linear(int(ndim / (2 * seqfrac)), int(ndim / (2 * seqfrac))),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                nn.BatchNorm1d(int(ndim / (2 * seqfrac)), eps=1e-2, affine=True),
                ZeroFC(int(ndim / (2 * seqfrac)), 2 * (ndim // 2) if self.affine else ndim // 2),
            )
            self.net[0].weight.data.normal_(0, 0.05)
            self.net[0].bias.data.zero_()
            self.net[3].weight.data.normal_(0, 0.05)
            self.net[3].bias.data.zero_()
        else:
            self.net = nn.Sequential(
                nn.Linear(ndim - ndim // 2, int(ndim / (2 * seqfrac))),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                nn.Linear(int(ndim / (2 * seqfrac)), int(ndim / (2 * seqfrac))),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                ZeroFC(int(ndim / (2 * seqfrac)), 2 * (ndim // 2) if self.affine else ndim // 2),
            )
            self.net[0].weight.data.normal_(0, 0.05)
            self.net[0].bias.data.zero_()
            self.net[2].weight.data.normal_(0, 0.05)
            self.net[2].bias.data.zero_()

    def forward(self, input):
        in_a, in_b = input.chunk(2, 1)
        if self.affine:
            log_s0, t = self.net(in_a).chunk(2, 1)
            log_s = torch.tanh(log_s0)
            s = torch.exp(log_s)
            out_b = (in_b + t) * s
            logdet = torch.sum(log_s.view(input.shape[0], -1), 1)
        else:
            net_out = self.net(in_a)
            out_b = in_b + net_out
            logdet = None
        return torch.cat([in_a, out_b], 1), logdet

    def reverse(self, output):
        out_a, out_b = output.chunk(2, 1)
        if self.affine:
            log_s0, t = self.net(out_a).chunk(2, 1)
            log_s = torch.tanh(log_s0)
            s = torch.exp(log_s)
            in_b = out_b / s - t
            logdet = -torch.sum(log_s.view(output.shape[0], -1), 1)
        else:
            net_out = self.net(out_a)
            in_b = out_b - net_out
            logdet = None
        return torch.cat([out_a, in_b], 1), logdet


class Flow(nn.Module):
    def __init__(self, ndim, affine=True, seqfrac=4, batch_norm=True):
        super().__init__()
        self.actnorm = ActNorm()
        self.actnorm2 = ActNorm()
        self.coupling = AffineCoupling(ndim, seqfrac=seqfrac, affine=affine, batch_norm=batch_norm)
        self.coupling2 = AffineCoupling(ndim, seqfrac=seqfrac, affine=affine, batch_norm=batch_norm)
        self.ndim = ndim

    def forward(self, input):
        logdet = 0
        out, det1 = self.actnorm(input)
        out, det2 = self.coupling(out)
        out = out[:, np.arange(self.ndim - 1, -1, -1)]
        out, det3 = self.actnorm2(out)
        out, det4 = self.coupling2(out)
        out = out[:, np.arange(self.ndim - 1, -1, -1)]
        logdet = logdet + det1
        if det2 is not None:
            logdet = logdet + det2
        logdet = logdet + det3
        if det4 is not None:
            logdet = logdet + det4
        return out, logdet

    def reverse(self, output):
        logdet = 0
        input = output[:, np.arange(self.ndim - 1, -1, -1)]
        input, det1 = self.coupling2.reverse(input)
        input, det2 = self.actnorm2.reverse(input)
        input = input[:, np.arange(self.ndim - 1, -1, -1)]
        input, det3 = self.coupling.reverse(input)
        input, det4 = self.actnorm.reverse(input)
        if det1 is not None:
            logdet = logdet + det1
        logdet = logdet + det2
        if det3 is not None:
            logdet = logdet + det3
        logdet = logdet + det4
        return input, logdet


class RealNVP(nn.Module):
    def __init__(self, ndim, n_flow, affine=True, seqfrac=4, permute='random', batch_norm=True):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.orders = []
        for i in range(n_flow):
            self.blocks.append(Flow(ndim, affine=affine, seqfrac=seqfrac, batch_norm=batch_norm))
            if permute == 'random':
                self.orders.append(np.random.RandomState(seed=i).permutation(ndim))
            elif permute == 'reverse':
                self.orders.append(np.arange(ndim - 1, -1, -1))
            else:
                self.orders.append(np.arange(ndim))
        self.inverse_orders = []
        for i in range(n_flow):
            self.inverse_orders.append(Order_inverse(self.orders[i]))

    def forward(self, input):
        logdet = 0
        out = input
        for i in range(len(self.blocks)):
            out, det = self.blocks[i](out)
            logdet = logdet + det
            out = out[:, self.orders[i]]
        return out, logdet

    def reverse(self, out):
        logdet = 0
        input = out
        for i in range(len(self.blocks) - 1, -1, -1):
            input = input[:, self.inverse_orders[i]]
            input, det = self.blocks[i].reverse(input)
            logdet = logdet + det
        return input, logdet


class Img_logscale(nn.Module):
    """Custom scale layer for image generation."""
    def __init__(self, scale=1):
        super().__init__()
        log_scale = torch.Tensor(np.log(scale) * np.ones(1))
        self.log_scale = nn.Parameter(log_scale)

    def forward(self):
        return self.log_scale


###############################################################################
# Forward Operator Functions
###############################################################################

def Obs_params_torch(obs, simim, snrcut=0.0, ttype='nfft'):
    """Generate the discrete Fourier transform matrices or nfft variables for complex visibilities."""
    obs_data = obs.unpack(['u', 'v', 'vis', 'sigma'])
    uv = np.hstack((obs_data['u'].reshape(-1, 1), obs_data['v'].reshape(-1, 1)))
    vu = np.hstack((obs_data['v'].reshape(-1, 1), obs_data['u'].reshape(-1, 1)))

    fft_pad_factor = ehc.FFT_PAD_DEFAULT
    p_rad = ehc.GRIDDER_P_RAD_DEFAULT
    npad = int(fft_pad_factor * np.max((simim.xdim, simim.ydim)))
    nfft_info_vis = NFFTInfo(simim.xdim, simim.ydim, simim.psize, simim.pulse, npad, p_rad, uv)
    pulsefac_vis = nfft_info_vis.pulsefac

    vu_scaled = np.array(vu * simim.psize * 2 * np.pi)
    ktraj_vis = torch.tensor(vu_scaled.T).unsqueeze(0)
    pulsefac_vis_torch = torch.tensor(np.concatenate([np.expand_dims(pulsefac_vis.real, 0),
                                                       np.expand_dims(pulsefac_vis.imag, 0)], 0))
    if ttype == 'direct':
        dft_mat = ftmatrix(simim.psize, simim.xdim, simim.ydim, uv, pulse=simim.pulse)
        dft_mat = np.expand_dims(dft_mat.T, -1)
        dft_mat = np.concatenate([dft_mat.real, dft_mat.imag], -1)
        dft_mat = torch.tensor(dft_mat, dtype=torch.float32)
    else:
        dft_mat = None

    if snrcut > 0:
        obs.add_cphase(count='min-cut0bl', uv_min=.1e9, snrcut=snrcut)
    else:
        obs.add_cphase(count='min-cut0bl', uv_min=.1e9)

    tc1 = obs.cphase['t1']
    tc2 = obs.cphase['t2']
    tc3 = obs.cphase['t3']

    cphase_map = np.zeros((len(obs.cphase['time']), 3))
    zero_symbol = 100000

    for k1 in range(cphase_map.shape[0]):
        for k2 in list(np.where(obs.data['time'] == obs.cphase['time'][k1])[0]):
            if obs.data['t1'][k2] == obs.cphase['t1'][k1] and obs.data['t2'][k2] == obs.cphase['t2'][k1]:
                cphase_map[k1, 0] = k2
                if k2 == 0:
                    cphase_map[k1, 0] = zero_symbol
            elif obs.data['t2'][k2] == obs.cphase['t1'][k1] and obs.data['t1'][k2] == obs.cphase['t2'][k1]:
                cphase_map[k1, 0] = -k2
                if k2 == 0:
                    cphase_map[k1, 0] = -zero_symbol
            elif obs.data['t1'][k2] == obs.cphase['t2'][k1] and obs.data['t2'][k2] == obs.cphase['t3'][k1]:
                cphase_map[k1, 1] = k2
                if k2 == 0:
                    cphase_map[k1, 1] = zero_symbol
            elif obs.data['t2'][k2] == obs.cphase['t2'][k1] and obs.data['t1'][k2] == obs.cphase['t3'][k1]:
                cphase_map[k1, 1] = -k2
                if k2 == 0:
                    cphase_map[k1, 1] = -zero_symbol
            elif obs.data['t1'][k2] == obs.cphase['t3'][k1] and obs.data['t2'][k2] == obs.cphase['t1'][k1]:
                cphase_map[k1, 2] = k2
                if k2 == 0:
                    cphase_map[k1, 2] = zero_symbol
            elif obs.data['t2'][k2] == obs.cphase['t3'][k1] and obs.data['t1'][k2] == obs.cphase['t1'][k1]:
                cphase_map[k1, 2] = -k2
                if k2 == 0:
                    cphase_map[k1, 2] = -zero_symbol

    cphase_ind1 = np.abs(cphase_map[:, 0]).astype(int)
    cphase_ind1[cphase_ind1 == zero_symbol] = 0
    cphase_ind2 = np.abs(cphase_map[:, 1]).astype(int)
    cphase_ind2[cphase_ind2 == zero_symbol] = 0
    cphase_ind3 = np.abs(cphase_map[:, 2]).astype(int)
    cphase_ind3[cphase_ind3 == zero_symbol] = 0
    cphase_sign1 = np.sign(cphase_map[:, 0])
    cphase_sign2 = np.sign(cphase_map[:, 1])
    cphase_sign3 = np.sign(cphase_map[:, 2])

    cphase_ind_list = [torch.tensor(cphase_ind1), torch.tensor(cphase_ind2), torch.tensor(cphase_ind3)]
    cphase_sign_list = [torch.tensor(cphase_sign1), torch.tensor(cphase_sign2), torch.tensor(cphase_sign3)]

    # Generate the discrete Fourier transform matrices for closure amp
    if snrcut > 0:
        obs.add_camp(debias=True, count='min', snrcut=snrcut)
        obs.add_logcamp(debias=True, count='min', snrcut=snrcut)
    else:
        obs.add_camp(debias=True, count='min')
        obs.add_logcamp(debias=True, count='min')

    tca1 = obs.camp['t1']
    tca2 = obs.camp['t2']
    tca3 = obs.camp['t3']
    tca4 = obs.camp['t4']

    camp_map = np.zeros((len(obs.camp['time']), 6))
    zero_symbol = 10000

    for k1 in range(camp_map.shape[0]):
        for k2 in list(np.where(obs.data['time'] == obs.camp['time'][k1])[0]):
            if obs.data['t1'][k2] == obs.camp['t1'][k1] and obs.data['t2'][k2] == obs.camp['t2'][k1]:
                camp_map[k1, 0] = k2
                if k2 == 0:
                    camp_map[k1, 0] = zero_symbol
            elif obs.data['t2'][k2] == obs.camp['t1'][k1] and obs.data['t1'][k2] == obs.camp['t2'][k1]:
                camp_map[k1, 0] = -k2
                if k2 == 0:
                    camp_map[k1, 0] = -zero_symbol
            elif obs.data['t1'][k2] == obs.camp['t1'][k1] and obs.data['t2'][k2] == obs.camp['t3'][k1]:
                camp_map[k1, 1] = k2
                if k2 == 0:
                    camp_map[k1, 1] = zero_symbol
            elif obs.data['t2'][k2] == obs.camp['t1'][k1] and obs.data['t1'][k2] == obs.camp['t3'][k1]:
                camp_map[k1, 1] = -k2
                if k2 == 0:
                    camp_map[k1, 1] = -zero_symbol
            elif obs.data['t1'][k2] == obs.camp['t1'][k1] and obs.data['t2'][k2] == obs.camp['t4'][k1]:
                camp_map[k1, 2] = k2
                if k2 == 0:
                    camp_map[k1, 2] = zero_symbol
            elif obs.data['t2'][k2] == obs.camp['t1'][k1] and obs.data['t1'][k2] == obs.camp['t4'][k1]:
                camp_map[k1, 2] = -k2
                if k2 == 0:
                    camp_map[k1, 2] = -zero_symbol
            elif obs.data['t1'][k2] == obs.camp['t2'][k1] and obs.data['t2'][k2] == obs.camp['t3'][k1]:
                camp_map[k1, 3] = k2
                if k2 == 0:
                    camp_map[k1, 3] = zero_symbol
            elif obs.data['t2'][k2] == obs.camp['t2'][k1] and obs.data['t1'][k2] == obs.camp['t3'][k1]:
                camp_map[k1, 3] = -k2
                if k2 == 0:
                    camp_map[k1, 3] = -zero_symbol
            elif obs.data['t1'][k2] == obs.camp['t2'][k1] and obs.data['t2'][k2] == obs.camp['t4'][k1]:
                camp_map[k1, 4] = k2
                if k2 == 0:
                    camp_map[k1, 4] = zero_symbol
            elif obs.data['t2'][k2] == obs.camp['t2'][k1] and obs.data['t1'][k2] == obs.camp['t4'][k1]:
                camp_map[k1, 4] = -k2
                if k2 == 0:
                    camp_map[k1, 4] = -zero_symbol
            elif obs.data['t1'][k2] == obs.camp['t3'][k1] and obs.data['t2'][k2] == obs.camp['t4'][k1]:
                camp_map[k1, 5] = k2
                if k2 == 0:
                    camp_map[k1, 5] = zero_symbol
            elif obs.data['t2'][k2] == obs.camp['t3'][k1] and obs.data['t1'][k2] == obs.camp['t4'][k1]:
                camp_map[k1, 5] = -k2
                if k2 == 0:
                    camp_map[k1, 5] = -zero_symbol

    camp_ind1 = np.abs(camp_map[:, 0]).astype(int)
    camp_ind1[camp_ind1 == zero_symbol] = 0
    camp_ind2 = np.abs(camp_map[:, 5]).astype(int)
    camp_ind2[camp_ind2 == zero_symbol] = 0
    camp_ind3 = np.abs(camp_map[:, 2]).astype(int)
    camp_ind3[camp_ind3 == zero_symbol] = 0
    camp_ind4 = np.abs(camp_map[:, 3]).astype(int)
    camp_ind4[camp_ind4 == zero_symbol] = 0
    camp_ind_list = [torch.tensor(camp_ind1), torch.tensor(camp_ind2), torch.tensor(camp_ind3), torch.tensor(camp_ind4)]

    return dft_mat, ktraj_vis, pulsefac_vis_torch, cphase_ind_list, cphase_sign_list, camp_ind_list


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


###############################################################################
# Main Functions
###############################################################################

def load_and_preprocess_data(args):
    """Load observation data and preprocess for imaging."""
    obs_path = args.obspath
    gt_path = args.impath
    npix = args.npix

    # Load observation
    obs = eh.obsdata.load_uvfits(obs_path)

    # Define the prior image for MEM regularizer
    flux_const = np.median(obs.unpack_bl('APEX', 'ALMA', 'amp')['amp'])
    prior_fwhm = args.prior_fwhm * eh.RADPERUAS
    fov = args.fov * eh.RADPERUAS
    zbl = flux_const

    prior = eh.image.make_square(obs, npix, fov).add_gauss(zbl, (prior_fwhm, prior_fwhm, 0, 0, 0))
    prior = prior.add_gauss(zbl * 1e-6, (prior_fwhm, prior_fwhm, 0, prior_fwhm, prior_fwhm))

    simim = prior.copy()
    simim.ra = obs.ra
    simim.dec = obs.dec
    simim.rf = obs.rf

    # Prepare observation data tensors
    data = {
        'obs': obs,
        'prior': prior,
        'simim': simim,
        'flux_const': flux_const,
        'npix': npix,
        'fov': fov,
        'gt_path': gt_path
    }

    return data


def forward_operator(data, args, device):
    """Construct the observation operator for interferometry imaging."""
    obs = data['obs']
    simim = data['simim']
    npix = data['npix']
    ttype = args.ttype

    # Create NUFFT operator
    nufft_ob = KbNufft(im_size=(npix, npix), numpoints=3)

    # Get observation parameters
    dft_mat, ktraj_vis, pulsefac_vis_torch, cphase_ind_list, cphase_sign_list, camp_ind_list = Obs_params_torch(
        obs, simim, snrcut=0.0, ttype=ttype
    )

    # Create EHT observation function
    eht_obs_torch = eht_observation_pytorch(
        npix, nufft_ob, dft_mat, ktraj_vis, pulsefac_vis_torch,
        cphase_ind_list, cphase_sign_list, camp_ind_list, device, ttype=ttype
    )

    forward_op = {
        'eht_obs_torch': eht_obs_torch,
        'nufft_ob': nufft_ob,
        'dft_mat': dft_mat,
        'ktraj_vis': ktraj_vis,
        'pulsefac_vis_torch': pulsefac_vis_torch,
        'cphase_ind_list': cphase_ind_list,
        'cphase_sign_list': cphase_sign_list,
        'camp_ind_list': camp_ind_list
    }

    return forward_op


def run_inversion(data, forward_op, args, device):
    """Run the inversion/optimization process using deep generative model."""
    obs = data['obs']
    prior = data['prior']
    npix = data['npix']
    flux_const = data['flux_const']
    eht_obs_torch = forward_op['eht_obs_torch']

    save_path = args.save_path
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Initialize generative model
    if args.model_form == 'realnvp':
        n_flow = args.n_flow
        affine = True
        img_generator = RealNVP(npix * npix, n_flow, affine=affine).to(device)

    logscale_factor = Img_logscale(scale=flux_const / (0.8 * npix * npix)).to(device)

    # Define loss functions
    Loss_center_img = Loss_center(device, center=npix / 2 - 0.5, dim=npix)
    Loss_flux_img = Loss_flux(flux_const)
    Loss_vis_img = Loss_vis_diff(obs.data['sigma'], device)
    Loss_cphase_img = Loss_angle_diff(obs.cphase['sigmacp'], device)
    Loss_logamp_img = Loss_logamp_diff(obs.data['sigma'], device)
    Loss_logca_img2 = Loss_logca_diff2(obs.logcamp['sigmaca'], device)

    # Loss weights
    camp_weight = 1.0
    cphase_weight = len(obs.cphase['cphase']) / len(obs.camp['camp'])
    visamp_weight = 0.0
    imgl1_weight = args.l1 * npix * npix / flux_const
    imgtsv_weight = args.tsv * npix * npix
    imgflux_weight = args.flux
    imgcenter_weight = args.center * 1e5 / (npix * npix)
    imgcrossentropy_weight = args.mem
    logdet_weight = 2.0 * args.logdet / len(obs.camp['camp'])

    # Prepare ground truth tensors
    vis_true = torch.Tensor(np.concatenate([np.expand_dims(obs.data['vis'].real, 0),
                                             np.expand_dims(obs.data['vis'].imag, 0)], 0)).to(device=device)
    visamp_true = torch.Tensor(np.array(np.abs(obs.data['vis']))).to(device=device)
    cphase_true = torch.Tensor(np.array(obs.cphase['cphase'])).to(device=device)
    camp_true = torch.Tensor(np.array(obs.camp['camp'])).to(device=device)
    logcamp_true = torch.Tensor(np.array(obs.logcamp['camp'])).to(device=device)
    prior_im = torch.Tensor(np.array(prior.imvec.reshape((npix, npix)))).to(device=device)

    # Optimizer
    lr = args.lr
    optimizer = optim.Adam(list(img_generator.parameters()) + list(logscale_factor.parameters()), lr=lr)

    # Training loop
    n_epoch = args.n_epoch
    n_batch = 32

    loss_all = {
        'total': [], 'cphase': [], 'logca': [], 'visamp': [],
        'logdet': [], 'flux': [], 'tsv': [], 'center': [], 'mem': [], 'l1': []
    }

    for k in range(n_epoch):
        if args.model_form == 'realnvp':
            z_sample = torch.randn(n_batch, npix * npix).to(device=device)

        # Generate image samples
        img_samp, logdet = img_generator.reverse(z_sample)
        img_samp = img_samp.reshape((-1, npix, npix))

        # Apply scale factor and softplus for positivity
        logscale_factor_value = logscale_factor.forward()
        scale_factor = torch.exp(logscale_factor_value)
        img = torch.nn.Softplus()(img_samp) * scale_factor
        det_softplus = torch.sum(img_samp - torch.nn.Softplus()(img_samp), (1, 2))
        det_scale = logscale_factor_value * npix * npix
        logdet = logdet + det_softplus + det_scale

        # Forward pass
        vis, visamp, cphase, logcamp = eht_obs_torch(img)
        golden_record_2 = {
        "inputs": {
            "data": data, # Contains obs, simim, npix
            "args": args, 
            "device": device,    # Contains ttype
        },
        "test_image (need move to gpu)": img.cpu(),
        "expected_outputs": {
            "vis": vis.cpu(),
            "vis_amp": visamp.cpu(),
            "cphase": cphase.cpu(),
            "logcamp": logcamp.cpu()
        }
    }
        with open("forward_operator.pkl", "wb") as f:
            pickle.dump(golden_record_2, f)


        # Compute losses
        loss_center = Loss_center_img(img) if imgcenter_weight > 0 else 0
        loss_l1 = Loss_l1(img) if imgl1_weight > 0 else 0
        loss_tsv = Loss_TSV(img) if imgtsv_weight > 0 else 0
        loss_cross_entropy = Loss_cross_entropy(prior_im, img) if imgcrossentropy_weight > 0 else 0
        loss_flux = Loss_flux_img(img) if imgflux_weight > 0 else 0
        loss_visamp = Loss_logamp_img(visamp_true, visamp) if visamp_weight > 0 else 0
        loss_cphase = Loss_cphase_img(cphase_true, cphase) if cphase_weight > 0 else 0
        loss_camp = Loss_logca_img2(logcamp_true, logcamp) if camp_weight > 0 else 0

        loss_data = camp_weight * loss_camp + cphase_weight * loss_cphase + visamp_weight * loss_visamp
        loss_prior = imgcrossentropy_weight * loss_cross_entropy + imgflux_weight * loss_flux + \
                     imgtsv_weight * loss_tsv + imgcenter_weight * loss_center + imgl1_weight * loss_l1

        loss = torch.mean(loss_data) + torch.mean(loss_prior) - logdet_weight * torch.mean(logdet)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(img_generator.parameters()) + list(logscale_factor.parameters()), args.clip)
        optimizer.step()

        # Record losses
        loss_all['total'].append(loss.detach().cpu().numpy())
        loss_all['cphase'].append(torch.mean(loss_cphase).detach().cpu().numpy() if cphase_weight > 0 else 0)
        loss_all['logca'].append(torch.mean(loss_camp).detach().cpu().numpy() if camp_weight > 0 else 0)
        loss_all['visamp'].append(torch.mean(loss_visamp).detach().cpu().numpy() if visamp_weight > 0 else 0)
        loss_all['logdet'].append(-torch.mean(logdet).detach().cpu().numpy() / (npix * npix))
        loss_all['flux'].append(torch.mean(loss_flux).detach().cpu().numpy() if imgflux_weight > 0 else 0)
        loss_all['tsv'].append(torch.mean(loss_tsv).detach().cpu().numpy() if imgtsv_weight > 0 else 0)
        loss_all['center'].append(torch.mean(loss_center).detach().cpu().numpy() if imgcenter_weight > 0 else 0)
        loss_all['mem'].append(torch.mean(loss_cross_entropy).detach().cpu().numpy() if imgcrossentropy_weight > 0 else 0)
        loss_all['l1'].append(torch.mean(loss_l1).detach().cpu().numpy() if imgl1_weight > 0 else 0)

        print(f"epoch: {k:}, loss: {loss_all['total'][-1]:.5f}, loss cphase: {loss_all['cphase'][-1]:.5f}, "
              f"loss camp: {loss_all['logca'][-1]:.5f}, loss visamp: {loss_all['visamp'][-1]:.5f}, "
              f"logdet: {loss_all['logdet'][-1]:.5f}")
        print(f"loss cross entropy: {loss_all['mem'][-1]:.5f}, loss tsv: {loss_all['tsv'][-1]:.5f}, "
              f"loss l1: {loss_all['l1'][-1]:.5f}, loss center: {loss_all['center'][-1]:.5f}, "
              f"loss flux: {loss_all['flux'][-1]:.5f}")

    # Save models and results
    model_suffix = f'_res{npix}flow{n_flow}logdet{args.logdet}_closure_fluxcentermemtsv'
    torch.save(img_generator.state_dict(), save_path + '/generativemodel_' + args.model_form + model_suffix)
    torch.save(logscale_factor.state_dict(), save_path + '/generativescale_' + args.model_form + model_suffix)
    np.save(save_path + '/generativeimage_' + args.model_form + model_suffix + '.npy',
            img.cpu().detach().numpy().squeeze())

    # Convert loss lists to arrays
    for key in loss_all:
        loss_all[key] = np.array(loss_all[key])
    np.save(save_path + '/loss_' + args.model_form + model_suffix + '.npy', loss_all)

    results = {
        'img_generator': img_generator,
        'logscale_factor': logscale_factor,
        'loss_all': loss_all,
        'final_images': img.cpu().detach().numpy()
    }

    return results


def evaluate_results(data, results, args, device):
    """Evaluate the results with metrics and visualization."""
    npix = data['npix']
    gt_path = data['gt_path']
    save_path = args.save_path

    img_generator = results['img_generator']
    logscale_factor = results['logscale_factor']

    # Generate samples for evaluation
    n_sample = 1024
    z_sample = torch.randn(n_sample, npix * npix).to(device=device)

    img_samp, logdet = img_generator.reverse(z_sample)
    img_samp = img_samp.reshape((-1, npix, npix))

    logscale_factor_value = logscale_factor.forward()
    scale_factor = torch.exp(logscale_factor_value)
    img = torch.nn.Softplus()(img_samp) * scale_factor
    image = img.detach().cpu().numpy()

    # Load ground truth and compute RMSE
    gt_file_path = gt_path
    try:
        with astropy.io.fits.open(gt_file_path) as hdul:
            ground_truth_image = np.expand_dims(hdul[0].data[::-1], axis=0)
        result_upscaled = zoom(image, 4, order=3)
        rmse_val_numpy = get_rmse_numpy(ground_truth_image, result_upscaled)
        print(f"\nRMSE (computed with NumPy): {rmse_val_numpy}")
    except Exception as e:
        print(f"Could not load ground truth for RMSE computation: {e}")
        rmse_val_numpy = None

    # t-SNE visualization
    X = image.reshape((-1, npix * npix))
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
    X_embedded = tsne.fit_transform(X)

    x = X_embedded[:, 0]
    y = X_embedded[:, 1]

    kmeans = KMeans(n_clusters=2, random_state=0).fit(X_embedded)

    plt.figure(figsize=(10, 6))
    plt.scatter(x[kmeans.labels_ == 0], y[kmeans.labels_ == 0], c='blue', marker='.', s=50)
    plt.scatter(x[kmeans.labels_ == 1], y[kmeans.labels_ == 1], c='red', marker='.', s=50)
    plt.xlabel('t-SNE Dimension #1', fontsize=16)
    plt.ylabel('t-SNE Dimension #2', fontsize=16)
    plt.savefig(os.path.join(save_path, 'tsne_cluster_plot.png'))
    plt.close()

    # Plot mean and std of each mode
    img_mean1 = np.mean(image[kmeans.labels_ == 0], 0)
    img_std1 = np.std(image[kmeans.labels_ == 0], 0)
    img_mean2 = np.mean(image[kmeans.labels_ == 1], 0)
    img_std2 = np.std(image[kmeans.labels_ == 1], 0)

    fig, axs = plt.subplots(2, 2, figsize=(8, 8))

    # Plot mode#1
    im = axs[0, 0].imshow(img_mean1, vmin=0, vmax=2.2e-2)
    axs[0, 0].set(ylabel='mode#1', xlabel='')
    cbar = fig.colorbar(im, ax=axs[0, 0])
    cbar.ax.tick_params(labelsize=8)

    im = axs[0, 1].imshow(img_std1, vmin=0, vmax=2.2e-3)
    axs[0, 1].set(ylabel=' ', xlabel='')
    cbar = fig.colorbar(im, ax=axs[0, 1])
    cbar.ax.tick_params(labelsize=8)

    # Plot mode#2
    im = axs[1, 0].imshow(img_mean2, vmin=0, vmax=2.2e-2)
    axs[1, 0].set(ylabel='mode#2', xlabel='mean')
    cbar = fig.colorbar(im, ax=axs[1, 0])
    cbar.ax.tick_params(labelsize=8)

    im = axs[1, 1].imshow(img_std2, vmin=0, vmax=2.2e-3)
    axs[1, 1].set(ylabel='', xlabel='std')
    cbar = fig.colorbar(im, ax=axs[1, 1])
    cbar.ax.tick_params(labelsize=8)

    for ax in axs.flat:
        ax.label_outer()
    fig.savefig(os.path.join(save_path, 'modes_plot.png'))
    plt.close()

    evaluation = {
        'rmse': rmse_val_numpy,
        'tsne_embedding': X_embedded,
        'kmeans_labels': kmeans.labels_,
        'mode1_mean': img_mean1,
        'mode1_std': img_std1,
        'mode2_mean': img_mean2,
        'mode2_std': img_std2,
        'samples': image
    }

    print("\nEvaluation complete. Results saved to:", save_path)

    return evaluation


###############################################################################
# Main Entry Point
###############################################################################

if __name__ == "__main__":
    plt.ion()

    parser = argparse.ArgumentParser(description="Deep Probabilistic Imaging Trainer for Interferometry")
    parser.add_argument("--cuda", default=0, type=int, help="cuda index in use")
    parser.add_argument("--obspath", default='../dataset/interferometry1/obs.uvfits', type=str,
                        help="EHT observation file path")
    parser.add_argument("--impath", default='../dataset/interferometry1/gt.fits', type=str,
                        help="ground-truth EHT image file path")
    parser.add_argument("--save_path", default='./save_path', type=str, help="file save path")
    parser.add_argument("--npix", default=32, type=int, help="image shape (pixels)")
    parser.add_argument("--fov", default=160, type=float, help="field of view of the image in micro-arcsecond")
    parser.add_argument("--prior_fwhm", default=50, type=float, help="fwhm of image prior in micro-arcsecond")
    parser.add_argument("--model_form", default='realnvp', type=str, help="form of the deep generative model")
    parser.add_argument("--n_flow", default=16, type=int, help="number of flows in RealNVP or Glow")
    parser.add_argument("--n_block", default=4, type=int, help="number of blocks in Glow")
    parser.add_argument("--lr", default=1e-4, type=float, help="learning rate")
    parser.add_argument("--n_epoch", default=30000, type=int, help="number of epochs for training RealNVP")
    parser.add_argument("--logdet", default=1.0, type=float, help="logdet weight")
    parser.add_argument("--l1", default=1.0, type=float, help="l1 prior weight")
    parser.add_argument("--tsv", default=100.0, type=float, help="tsv prior weight")
    parser.add_argument("--flux", default=1000.0, type=float, help="flux prior weight")
    parser.add_argument("--center", default=1.0, type=float, help="centering prior weight")
    parser.add_argument("--mem", default=1024.0, type=float, help="mem prior weight")
    parser.add_argument("--clip", default=0.1, type=float, help="gradient clip for neural network training")
    parser.add_argument("--ttype", default='nfft', type=str, help="fourier transform computation method")

    args = parser.parse_args()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        device = torch.device('cuda:{}'.format(args.cuda))

    print("=" * 60)
    print("Deep Probabilistic Imaging for Interferometry")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Observation path: {args.obspath}")
    print(f"Image size: {args.npix}x{args.npix}")
    print(f"Number of epochs: {args.n_epoch}")
    print("=" * 60)

    # Step 1: Load and preprocess data
    print("\n[Step 1] Loading and preprocessing data...")

    data = load_and_preprocess_data(args)
    golden_record_1 = {
        "inputs": {
            "args": args,     # Contains ttype
        },
        "expected_outputs": {
            "data": data,
        }
    }
    with open("load_and_preprocess_data.pkl", "wb") as f:
        pickle.dump(golden_record_1, f)


    # Step 2: Construct forward operator
    print("\n[Step 2] Constructing forward operator...")
    forward_op = forward_operator(data, args, device)

    # Step 3: Run inversion
    print("\n[Step 3] Running inversion...")
    results = run_inversion(data, forward_op, args, device)
    golden_record_3 = {
        "inputs": {
            "data": data,
            "args": args,
            "device": device,     # Contains ttype
        },
    }
    with open("run_inversion.pkl", "wb") as f:
        pickle.dump(golden_record_3, f)


    # Step 4: Evaluate results
    print("\n[Step 4] Evaluating results...")
    
    evaluation = evaluate_results(data, results, args, device) ## results only used this 2 saved models
    golden_record_4 = {
        "inputs": {
            "data": data,
            "args": args,
            "device": device,     # Contains ttype
        },
        "expected_outputs": {
            "evaluation": evaluation,
        }
    }
    with open("evaluate_results.pkl", "wb") as f:
        pickle.dump(golden_record_4, f)
    print("\n" + "=" * 60)
    print("Processing complete!")
    print("=" * 60)