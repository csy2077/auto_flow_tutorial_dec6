import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from ehtim.observing.obs_helpers import *
import torch
from torch import nn
import numpy as np


# --- Extracted Dependencies ---

def Order_inverse(order):
    """Compute inverse permutation order."""
    order_inv = []
    for k in range(len(order)):
        for i in range(len(order)):
            if order[i] == k:
                order_inv.append(i)
    return np.array(order_inv)

def Loss_angle_diff(sigma, device):
    """Closure phase difference loss."""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        angle_true = y_true * np.pi / 180
        angle_pred = y_pred * np.pi / 180
        return 2.0 * torch.mean((1 - torch.cos(angle_true - angle_pred)) / (sigma * np.pi / 180) ** 2, 1)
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

def Loss_l1(y_pred):
    """Image prior - sparsity loss."""
    return torch.mean(torch.abs(y_pred), (-1, -2))

def Loss_TSV(y_pred):
    """Image prior - total squared variation loss."""
    return torch.mean((y_pred[:, 1::, :] - y_pred[:, 0:-1, :]) ** 2, (-1, -2)) + \
           torch.mean((y_pred[:, :, 1::] - y_pred[:, :, 0:-1]) ** 2, (-1, -2))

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
