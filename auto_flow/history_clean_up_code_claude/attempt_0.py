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
# Helper Functions and Classes
###############################################################################

def Loss_angle_diff(sigma, device):
    """Closure phase difference loss"""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        angle_true = y_true * np.pi / 180
        angle_pred = y_pred * np.pi / 180
        return 2.0*torch.mean((1 - torch.cos(angle_true - angle_pred))/(sigma*np.pi/180)**2, 1)
    return func


def Loss_logca_diff(sigma, device):
    """Log closure amp difference loss (computed based on closure amp and its std)"""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean((y_true/sigma)**2 * (torch.log(y_true)-torch.log(y_pred))**2, 1)
    return func


def Loss_logca_diff2(sigma, device):
    """Log closure amp difference loss (computed based on log closure amp and its std)"""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean((y_true - y_pred)**2/(sigma)**2, 1)
    return func


def Loss_vis_diff(sigma, device):
    """Visibility difference loss"""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean(((y_true[0]-y_pred[:, 0])**2+(y_true[1]-y_pred[:, 1])**2)/(sigma)**2, 1)
    return func


def Loss_logamp_diff(sigma, device):
    """Log amp difference loss"""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean((y_true)**2/(sigma)**2 * (torch.log(y_true)-torch.log(y_pred))**2, 1)
    return func


def Loss_visamp_diff(sigma, device):
    """Visibility amp difference loss"""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean((y_true-y_pred)**2/(sigma)**2, 1)
    return func


def Loss_l1(y_pred):
    """Image prior - sparsity loss"""
    return torch.mean(torch.abs(y_pred), (-1, -2))


def Loss_TSV(y_pred):
    """Image prior - total squared variation loss"""
    return torch.mean((y_pred[:, 1::, :] - y_pred[:, 0:-1, :])**2, (-1, -2)) + torch.mean((y_pred[:, :, 1::] - y_pred[:, :, 0:-1])**2, (-1, -2))


def Loss_TV(y_pred):
    """Image prior - total variation loss"""
    return torch.mean(torch.abs(y_pred[:, 1::, :] - y_pred[:, 0:-1, :]), (-1, -2)) + torch.mean(torch.abs(y_pred[:, :, 1::] - y_pred[:, :, 0:-1]), (-1, -2))


def Loss_flux(flux):
    """Image prior - flux loss"""
    def func(y_pred):
        return (torch.sum(y_pred, (-1, -2)) - flux)**2
    return func


def Loss_center(device, center=15.5, dim=32):
    """Image prior - centering loss"""
    X = np.concatenate([np.arange(dim).reshape((1, dim))] * dim, 0)
    Y = np.concatenate([np.arange(dim).reshape((dim, 1))] * dim, 1)
    X = torch.Tensor(X).type(torch.float32).to(device=device)
    Y = torch.Tensor(Y).type(torch.float32).to(device=device)
    def func(y_pred):
        y_pred_flux = torch.mean(y_pred, (-1, -2))
        xc_pred_norm = torch.mean(y_pred * X, (-1, -2)) / y_pred_flux
        yc_pred_norm = torch.mean(y_pred * Y, (-1, -2)) / y_pred_flux
        loss = 0.5 * ((xc_pred_norm-center)**2 + (yc_pred_norm-center)**2)
        return loss
    return func


def Loss_cross_entropy(y_true, y_pred):
    """Image prior - cross entropy loss (measuring difference between recon and reference images)"""
    loss = torch.mean(y_pred * (torch.log(y_pred + 1e-12) - torch.log(y_true + 1e-12)), (-1, -2))
    return loss


def torch_complex_mul(x, y):
    """Complex multiplication in pytorch"""
    xy_real = x[:, :, 0:1] * y[0:1] - x[:, :, 1::] * y[1::]
    xy_imag = x[:, :, 0:1] * y[1::] + x[:, :, 1::] * y[0:1]
    return torch.cat([xy_real, xy_imag], -2)


def get_rmse_numpy(ground_truth, computed_result):
    """Compute RMSE between ground truth and computed result"""
    diff = ground_truth - computed_result
    squared_diff = np.square(diff)
    mean_squared_error = np.mean(squared_diff)
    return np.sqrt(mean_squared_error)


def Order_inverse(order):
    """Compute inverse permutation order"""
    order_inv = []
    for k in range(len(order)):
        for i in range(len(order)):
            if order[i] == k:
                order_inv.append(i)
    return np.array(order_inv)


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
                nn.Linear(ndim-ndim//2, int(ndim / (2*seqfrac))),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                nn.BatchNorm1d(int(ndim / (2*seqfrac)), eps=1e-2, affine=True),
                nn.Linear(int(ndim / (2*seqfrac)), int(ndim / (2*seqfrac))),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                nn.BatchNorm1d(int(ndim / (2*seqfrac)), eps=1e-2, affine=True),
                ZeroFC(int(ndim / (2*seqfrac)), 2*(ndim // 2) if self.affine else ndim // 2),
            )
            self.net[0].weight.data.normal_(0, 0.05)
            self.net[0].bias.data.zero_()
            self.net[3].weight.data.normal_(0, 0.05)
            self.net[3].bias.data.zero_()
        else:
            self.net = nn.Sequential(
                nn.Linear(ndim-ndim//2, int(ndim / (2*seqfrac))),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                nn.Linear(int(ndim / (2*seqfrac)), int(ndim / (2*seqfrac))),
                nn.LeakyReLU(negative_slope=0.01, inplace=True),
                ZeroFC(int(ndim / (2*seqfrac)), 2*(ndim // 2) if self.affine else ndim // 2),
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
        out = out[:, np.arange(self.ndim-1, -1, -1)]
        out, det3 = self.actnorm2(out)
        out, det4 = self.coupling2(out)
        out = out[:, np.arange(self.ndim-1, -1, -1)]
        logdet = logdet + det1
        if det2 is not None:
            logdet = logdet + det2
        logdet = logdet + det3
        if det4 is not None:
            logdet = logdet + det4
        return out, logdet

    def reverse(self, output):
        logdet = 0
        input = output[:, np.arange(self.ndim-1, -1, -1)]
        input, det1 = self.coupling2.reverse(input)
        input, det2 = self.actnorm2.reverse(input)
        input = input[:, np.arange(self.ndim-1, -1, -1)]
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
                self.orders.append(np.arange(ndim-1, -1, -1))
            else:
                print('We can only do no permutation, random permutation or reverse permutation in affine coupling layer. Using no permutation by default!')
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
        for i in range(len(self.blocks)-1, -1, -1):
            input = input[:, self.inverse_orders[i]]
            input, det = self.blocks[i].reverse(input)
            logdet = logdet + det
        return input, logdet


class Img_logscale(nn.Module):
    """Custom Linear layer but mimics a standard linear layer"""
    def __init__(self, scale=1):
        super().__init__()
        log_scale = torch.Tensor(np.log(scale)*np.ones(1))
        self.log_scale = nn.Parameter(log_scale)

    def forward(self):
        return self.log_scale


###############################################################################
# Main Functions
###############################################################################

def load_and_preprocess_data(args, device):
    """
    Load observation data and preprocess it for interferometry imaging.
    
    Args:
        args: Command line arguments containing paths and parameters
        device: PyTorch device (CPU or CUDA)
    
    Returns:
        obs: EHT observation object
        simim: Simulation image object
        prior: Prior image for MEM regularizer
        flux_const: Flux constant
        data_tensors: Dictionary containing observation data as tensors
    """
    obs_path = args.obspath
    npix = args.npix
    
    # Load observation data
    obs = eh.obsdata.load_uvfits(obs_path)
    
    # Define the prior image for MEM regularizer
    flux_const = np.median(obs.unpack_bl('APEX', 'ALMA', 'amp')['amp'])
    prior_fwhm = args.prior_fwhm * eh.RADPERUAS
    fov = args.fov * eh.RADPERUAS
    zbl = flux_const
    
    prior = eh.image.make_square(obs, npix, fov).add_gauss(zbl, (prior_fwhm, prior_fwhm, 0, 0, 0))
    prior = prior.add_gauss(zbl*1e-6, (prior_fwhm, prior_fwhm, 0, prior_fwhm, prior_fwhm))
    
    simim = prior.copy()
    simim.ra = obs.ra
    simim.dec = obs.dec
    simim.rf = obs.rf
    
    # Prepare observation data tensors
    vis_true = torch.Tensor(np.concatenate([
        np.expand_dims(obs.data['vis'].real, 0),
        np.expand_dims(obs.data['vis'].imag, 0)
    ], 0)).to(device=device)
    
    visamp_true = torch.Tensor(np.array(np.abs(obs.data['vis']))).to(device=device)
    cphase_true = torch.Tensor(np.array(obs.cphase['cphase'])).to(device=device)
    camp_true = torch.Tensor(np.array(obs.camp['camp'])).to(device=device)
    logcamp_true = torch.Tensor(np.array(obs.logcamp['camp'])).to(device=device)
    prior_im = torch.Tensor(np.array(prior.imvec.reshape((npix, npix)))).to(device=device)
    
    data_tensors = {
        'vis_true': vis_true,
        'visamp_true': visamp_true,
        'cphase_true': cphase_true,
        'camp_true': camp_true,
        'logcamp_true': logcamp_true,
        'prior_im': prior_im
    }
    
    return obs, simim, prior, flux_const, data_tensors


def forward_operator(obs, simim, npix, device, ttype='nfft', snrcut=0.0):
    """
    Construct the observation/forward operator for interferometry imaging.
    
    Args:
        obs: EHT observation object
        simim: Simulation image object
        npix: Number of pixels
        device: PyTorch device
        ttype: Fourier transform computation method ('nfft' or 'direct')
        snrcut: SNR cutoff for closure quantities
    
    Returns:
        eht_obs_torch: Forward operator function
        obs: Updated observation object with closure quantities
    """
    # Get observation parameters
    dft_mat, ktraj_vis, pulsefac_vis_torch, cphase_ind_list, cphase_sign_list, camp_ind_list = Obs_params_torch(
        obs, simim, snrcut=snrcut, ttype=ttype
    )
    
    # Create NUFFT object
    nufft_ob = KbNufft(im_size=(npix, npix), numpoints=3)
    
    # Create EHT observation function
    eht_obs_torch = eht_observation_pytorch(
        npix, nufft_ob, dft_mat, ktraj_vis, pulsefac_vis_torch,
        cphase_ind_list, cphase_sign_list, camp_ind_list, device, ttype=ttype
    )
    
    return eht_obs_torch, obs


def Obs_params_torch(obs, simim, snrcut=0.0, ttype='nfft'):
    """
    Generate the discrete Fourier transform matrices or NFFT variables for complex visibilities.
    """
    obs_data = obs.unpack(['u', 'v', 'vis', 'sigma'])
    uv = np.hstack((obs_data['u'].reshape(-1,1), obs_data['v'].reshape(-1,1)))
    vu = np.hstack((obs_data['v'].reshape(-1,1), obs_data['u'].reshape(-1,1)))

    fft_pad_factor = ehc.FFT_PAD_DEFAULT
    p_rad = ehc.GRIDDER_P_RAD_DEFAULT
    npad = int(fft_pad_factor * np.max((simim.xdim, simim.ydim)))
    nfft_info_vis = NFFTInfo(simim.xdim, simim.ydim, simim.psize, simim.pulse, npad, p_rad, uv)
    pulsefac_vis = nfft_info_vis.pulsefac

    vu_scaled = np.array(vu * simim.psize * 2 * np.pi)
    ktraj_vis = torch.tensor(vu_scaled.T).unsqueeze(0)
    pulsefac_vis_torch = torch.tensor(np.concatenate([
        np.expand_dims(pulsefac_vis.real, 0),
        np.expand_dims(pulsefac_vis.imag, 0)
    ], 0))
    
    if ttype == 'direct':
        dft_mat = ftmatrix(simim.psize, simim.xdim, simim.ydim, uv, pulse=simim.pulse)
        dft_mat = np.expand_dims(dft_mat.T, -1)
        dft_mat = np.concatenate([dft_mat.real, dft_mat.imag], -1)
        dft_mat = torch.tensor(dft_mat, dtype=torch.float32)
    else:
        dft_mat = None

    # Add closure phases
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
        for k2 in list(np.where(obs.data['time']==obs.cphase['time'][k1])[0]):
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
    cphase_ind1[cphase_ind1==zero_symbol] = 0
    cphase_ind2 = np.abs(cphase_map[:, 1]).astype(int)
    cphase_ind2[cphase_ind2==zero_symbol] = 0
    cphase_ind3 = np.abs(cphase_map[:, 2]).astype(int)
    cphase_ind3[cphase_ind3==zero_symbol] = 0
    cphase_sign1 = np.sign(cphase_map[:, 0])
    cphase_sign2 = np.sign(cphase_map[:, 1])
    cphase_sign3 = np.sign(cphase_map[:, 2])

    cphase_ind_list = [torch.tensor(cphase_ind1), torch.tensor(cphase_ind2), torch.tensor(cphase_ind3)]
    cphase_sign_list = [torch.tensor(cphase_sign1), torch.tensor(cphase_sign2), torch.tensor(cphase_sign3)]

    # Add closure amplitudes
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
        for k2 in list(np.where(obs.data['time']==obs.camp['time'][k1])[0]):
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