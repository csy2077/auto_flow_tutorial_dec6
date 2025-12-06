

Here is the corrected and enhanced Section 6 of the tutorial.

***

# Section 6: Core Loop of Inverse Algorithm (Focus!)

In this section, we build the engine of our computational imaging framework. This is the critical bridge where theory becomes execution. We will define the **Loss Functions** that enforce physical constraints, construct the **RealNVP Normalizing Flow** (our image generator), and implement the **Optimization Loop** (`run_inversion`) that iteratively refines the reconstruction.

### 6.1 Loss Functions: Measuring Fit and Priors

These functions quantify how well our reconstruction matches the telescope data and adheres to physical priors.

**1. `Loss_angle_diff(sigma, device)`**
*   **Purpose:** Computes the "Closure Phase" loss.
*   **Mechanism:** Closure phase is a robust observable independent of station phase errors. We measure the difference between true and predicted angles using a cosine metric: $2 \cdot (1 - \cos(\theta_{true} - \theta_{pred}))$. This naturally handles phase wrapping (e.g., $359^\circ \approx 1^\circ$). The result is weighted by the measurement error `sigma`.

**2. `Loss_logca_diff2(sigma, device)`**
*   **Purpose:** Computes "Log Closure Amplitude" loss.
*   **Mechanism:** Like closure phase, this is robust against station gain errors. It computes the Mean Squared Error (MSE) of the log-amplitudes, normalized by variance $\sigma^2$.

**3. `Loss_vis_diff(sigma, device)`**
*   **Purpose:** Complex Visibility loss.
*   **Mechanism:** Measures the Euclidean distance in the complex plane: $(Re_{true} - Re_{pred})^2 + (Im_{true} - Im_{pred})^2$, normalized by $\sigma^2$.

**4. `Loss_logamp_diff(sigma, device)`**
*   **Purpose:** Log Amplitude loss.
*   **Mechanism:** Penalizes differences in the logarithm of visibility amplitudes, crucial for astronomical signals spanning many orders of magnitude.

**5. `Loss_l1(y_pred)`**
*   **Purpose:** Sparsity prior.
*   **Mechanism:** Calculates the mean absolute value of pixels. Minimizing this suppresses noise in empty sky regions.

**6. `Loss_TSV(y_pred)`**
*   **Purpose:** Total Squared Variation (TSV) prior.
*   **Mechanism:** Enforces smoothness by penalizing squared differences between adjacent pixels (horizontal and vertical gradients).

**7. `Loss_flux(flux)`**
*   **Purpose:** Total Flux constraint.
*   **Mechanism:** Enforces that the sum of all image pixels equals the known total flux (in Jansky).

**8. `Loss_center(device, center=15.5, dim=32)`**
*   **Purpose:** Centering prior.
*   **Mechanism:** Prevents the image from drifting. It computes the "center of mass" of the image and penalizes its distance from the grid center.

**9. `Loss_cross_entropy(y_true, y_pred)`**
*   **Purpose:** Reference image regularizer (MEM).
*   **Mechanism:** Uses cross-entropy to keep the reconstruction somewhat similar to a low-resolution prior `y_true`.

### 6.2 Normalizing Flow Architecture: The Generator

We use a RealNVP (Real Non-Volume Preserving) flow to learn the image distribution.

**10. `Order_inverse(order)`**
*   **Purpose:** Utility to invert a permutation array (i.e., "un-shuffle" indices).

**11. `class ActNorm(nn.Module)`**
*   **Purpose:** Activation Normalization.
*   **Mechanism:** Learns a scale and bias per channel, initialized by the first batch of data. Crucially, it tracks the `logdet` (log determinant of the Jacobian) for probability density estimation.

**12. `class ZeroFC(nn.Module)`**
*   **Purpose:** Zero-initialized Fully Connected layer.
*   **Mechanism:** Initializes weights to zero so the network starts as an identity function, stabilizing training.

**13. `class AffineCoupling(nn.Module)`**
*   **Purpose:** The core RealNVP block.
*   **Mechanism:** Splits input into two halves ($x_a, x_b$). Transforms $x_b$ based on $x_a$ while keeping $x_a$ fixed: $y_b = (x_b + t(x_a)) \cdot \exp(s(x_a))$. This triangular structure makes the Jacobian determinant trivial to compute.

**14. `class Flow(nn.Module)`**
*   **Purpose:** One full flow step.
*   **Mechanism:** Chains `ActNorm` $\to$ `AffineCoupling` $\to$ `ActNorm` $\to$ `AffineCoupling`.

**15. `class RealNVP(nn.Module)`**
*   **Purpose:** The complete Generator.
*   **Mechanism:** Stacks multiple `Flow` blocks, permuting pixel order between them to mix information.

**16. `class Img_logscale(nn.Module)`**
*   **Purpose:** Global flux scaling.
*   **Mechanism:** A learnable scalar to adjust the overall brightness of the generated image.

### 6.3 Optimization Loop (Crucial!)

**17. `run_inversion(args, obs, ...)`**
*   **Purpose:** The main training function.
*   **Mechanism:**
    1.  Initializes `RealNVP` and loss functions.
    2.  Loops through epochs, sampling noise and generating images.
    3.  Passes images through the **forward model** (`eht_obs_torch`) to simulate telescope data.
    4.  Computes weighted loss (Data + Priors).
    5.  Backpropagates and updates weights.
    6.  Returns the trained model and loss history.

---

### Implementation Code

Copy the code below exactly. Note that `run_inversion` is the **main entry point** required by the test script.

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# --- Loss Functions ---

def Loss_angle_diff(sigma, device):
    """Closure phase difference loss"""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        angle_true = y_true * np.pi / 180
        angle_pred = y_pred * np.pi / 180
        # Metric: 2 * (1 - cos(diff)) / sigma^2
        return 2.0 * torch.mean((1 - torch.cos(angle_true - angle_pred)) / (sigma * np.pi / 180) ** 2, 1)
    return func

def Loss_logca_diff2(sigma, device):
    """Log closure amp difference loss"""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        return torch.mean((y_true - y_pred) ** 2 / (sigma) ** 2, 1)
    return func

def Loss_vis_diff(sigma, device):
    """Visibility difference loss (Real/Imag parts)"""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        # y_true[0] is real part, y_true[1] is imag part
        # y_pred[:, 0] is real part, y_pred[:, 1] is imag part
        return torch.mean(((y_true[0] - y_pred[:, 0]) ** 2 + (y_true[1] - y_pred[:, 1]) ** 2) / (sigma) ** 2, 1)
    return func

def Loss_logamp_diff(sigma, device):
    """Log amp difference loss"""
    sigma = torch.Tensor(sigma).type(torch.float32).to(device=device)
    def func(y_true, y_pred):
        # We assume y_true are amplitudes
        return torch.mean((y_true) ** 2 / (sigma) ** 2 * (torch.log(y_true) - torch.log(y_pred)) ** 2, 1)
    return func

def Loss_l1(y_pred):
    """Image prior - sparsity"""
    return torch.mean(torch.abs(y_pred), (-1, -2))

def Loss_TSV(y_pred):
    """Image prior - total squared variation (smoothness)"""
    # Diff in x direction + Diff in y direction
    return torch.mean((y_pred[:, 1::, :] - y_pred[:, 0:-1, :]) ** 2, (-1, -2)) + \
           torch.mean((y_pred[:, :, 1::] - y_pred[:, :, 0:-1]) ** 2, (-1, -2))

def Loss_flux(flux):
    """Image prior - total flux constraint"""
    def func(y_pred):
        return (torch.sum(y_pred, (-1, -2)) - flux) ** 2
    return func

def Loss_center(device, center=15.5, dim=32):
    """Image prior - centering loss"""
    # Create meshgrid for center of mass calculation
    X = np.concatenate([np.arange(dim).reshape((1, dim))] * dim, 0)
    Y = np.concatenate([np.arange(dim).reshape((dim, 1))] * dim, 1)
    X = torch.Tensor(X).type(torch.float32).to(device=device)
    Y = torch.Tensor(Y).type(torch.float32).to(device=device)
    
    def func(y_pred):
        y_pred_flux = torch.mean(y_pred, (-1, -2))
        # Avoid division by zero with small epsilon implicit or expected non-zero flux
        xc_pred_norm = torch.mean(y_pred * X, (-1, -2)) / y_pred_flux
        yc_pred_norm = torch.mean(y_pred * Y, (-1, -2)) / y_pred_flux
        loss = 0.5 * ((xc_pred_norm - center) ** 2 + (yc_pred_norm - center) ** 2)
        return loss
    return func

def Loss_cross_entropy(y_true, y_pred):
    """Image prior - cross entropy against reference image"""
    loss = torch.mean(y_pred * (torch.log(y_pred + 1e-12) - torch.log(y_true + 1e-12)), (-1, -2))
    return loss

# --- Helper Functions ---

def Order_inverse(order):
    """Compute inverse permutation order"""
    order_inv = []
    for k in range(len(order)):
        for i in range(len(order)):
            if order[i] == k:
                order_inv.append(i)
    return np.array(order_inv)

# --- Neural Network Modules ---

class ActNorm(nn.Module):
    """Activation Normalization Layer"""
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
    """Zero-initialized Fully Connected Layer"""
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
    """Affine Coupling Layer"""
    def __init__(self, ndim, seqfrac=4, affine=True, batch_norm=True):
        super().__init__()
        self.affine = affine
        self.batch_norm = batch_norm
        # Define the network that transforms the split input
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
            # Custom initialization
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
    """Single Flow Block: ActNorm -> Coupling -> ActNorm -> Coupling"""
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
        # Flip dimensions for the second half
        out = out[:, np.arange(self.ndim - 1, -1, -1)]
        out, det3 = self.actnorm2(out)
        out, det4 = self.coupling2(out)
        out = out[:, np.arange(self.ndim - 1, -1, -1)]
        
        logdet = logdet + det1
        if det2 is not None: logdet = logdet + det2
        logdet = logdet + det3
        if det4 is not None: logdet = logdet + det4
        return out, logdet

    def reverse(self, output):
        logdet = 0
        input = output[:, np.arange(self.ndim - 1, -1, -1)]
        input, det1 = self.coupling2.reverse(input)
        input, det2 = self.actnorm2.reverse(input)
        input = input[:, np.arange(self.ndim - 1, -1, -1)]
        input, det3 = self.coupling.reverse(input)
        input, det4 = self.actnorm.reverse(input)
        
        if det1 is not None: logdet = logdet + det1
        logdet = logdet + det2
        if det3 is not None: logdet = logdet + det3
        logdet = logdet + det4
        return input, logdet

class RealNVP(nn.Module):
    """RealNVP Main Architecture"""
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
    """Learnable Image Scale Factor"""
    def __init__(self, scale=1):
        super().__init__()
        log_scale = torch.Tensor(np.log(scale) * np.ones(1))
        self.log_scale = nn.Parameter(log_scale)

    def forward(self):
        return self.log_scale

# --- Main Optimization Loop ---

def run_inversion(args, obs, simim, prior, flux_const, device, eht_obs_torch):
    """
    Main loop for reconstructing the image.
    
    Args:
        args: Configuration arguments (npix, n_flow, etc.)
        obs: Observation object containing data
        simim: Simulation image (unused directly, but kept for API consistency)
        prior: Prior image object
        flux_const: Target flux value
        device: Torch device (cpu/cuda)
        eht_obs_torch: Forward operator function
    """
    npix = args.npix
    n_flow = args.n_flow
    
    # 1. Initialize Model
    if args.model_form == 'realnvp':
        affine = True
        img_generator = RealNVP(npix * npix, n_flow, affine=affine).to(device)
    
    logscale_factor = Img_logscale(scale=flux_const / (0.8 * npix * npix)).to(device)
    
    # 2. Instantiate Loss Functions
    # Note: We pass dim=npix to center loss, and use obs data for others
    Loss_center_img = Loss_center(device, center=npix / 2 - 0.5, dim=npix)
    Loss_flux_img = Loss_flux(flux_const)
    Loss_vis_img = Loss_vis_diff(obs.data['sigma'], device)
    Loss_cphase_img = Loss_angle_diff(obs.cphase['sigmacp'], device)
    Loss_logamp_img = Loss_logamp_diff(obs.data['sigma'], device)
    Loss_logca_img2 = Loss_logca_diff2(obs.logcamp['sigmaca'], device)
    
    # 3. Calculate Loss Weights
    camp_weight = 1.0
    cphase_weight = len(obs.cphase['cphase']) / len(obs.camp['camp'])
    visamp_weight = 0.0
    imgl1_weight = args.l1 * npix * npix / flux_const
    imgtsv_weight = args.tsv * npix * npix
    imgflux_weight = args.flux
    imgcenter_weight = args.center * 1e5 / (npix * npix)
    imgcrossentropy_weight = args.mem
    logdet_weight = 2.0 * args.logdet / len(obs.camp['camp'])
    
    # 4. Prepare Data Tensors on Device
    vis_true = torch.Tensor(np.concatenate([np.expand_dims(obs.data['vis'].real, 0),
                                             np.expand_dims(obs.data['vis'].imag, 0)], 0)).to(device=device)
    visamp_true = torch.Tensor(np.array(np.abs(obs.data['vis']))).to(device=device)
    cphase_true = torch.Tensor(np.array(obs.cphase['cphase'])).to(device=device)
    camp_true = torch.Tensor(np.array(obs.camp['camp'])).to(device=device)
    logcamp_true = torch.Tensor(np.array(obs.logcamp['camp'])).to(device=device)
    prior_im = torch.Tensor(np.array(prior.imvec.reshape((npix, npix)))).to(device=device)
    
    # 5. Optimizer
    lr = args.lr
    optimizer = optim.Adam(list(img_generator.parameters()) + list(logscale_factor.parameters()), lr=lr)
    n_epoch = args.n_epoch
    
    # History Lists
    loss_list = []
    loss_prior_list = []
    loss_cphase_list = []
    loss_logca_list = []
    loss_visamp_list = []
    logdet_list = []
    loss_center_list = []
    loss_tsv_list = []
    loss_flux_list = []
    loss_cross_entropy_list = []
    loss_l1_list = []
    
    n_batch = 32
    
    # 6. Training Loop
    for k in range(n_epoch):
        # A. Sample Noise
        z_sample = torch.randn(n_batch, npix * npix).to(device=device)
        
        # B. Generate Image
        img_samp, logdet = img_generator.reverse(z_sample)
        img_samp = img_samp.reshape((-1, npix, npix))
        
        # C. Enforce Physics (Positivity + Flux Scaling)
        logscale_factor_value = logscale_factor.forward()
        scale_factor = torch.exp(logscale_factor_value)
        
        # Softplus ensures positivity
        img = torch.nn.Softplus()(img_samp) * scale_factor
        
        # Adjust logdet for Softplus and Scaling transformation
        det_softplus = torch.sum(img_samp - torch.nn.Softplus()(img_samp), (1, 2))
        det_scale = logscale_factor_value * npix * npix
        logdet = logdet + det_softplus + det_scale
        
        # D. Forward Pass (Observe)
        vis, visamp, cphase, logcamp = eht_obs_torch(img)
        
        # E. Compute Individual Losses
        loss_center = Loss_center_img(img) if imgcenter_weight > 0 else torch.tensor(0.0).to(device)
        loss_l1 = Loss_l1(img) if imgl1_weight > 0 else torch.tensor(0.0).to(device)
        loss_tsv = Loss_TSV(img) if imgtsv_weight > 0 else torch.tensor(0.0).to(device)
        loss_cross_entropy = Loss_cross_entropy(prior_im, img) if imgcrossentropy_weight > 0 else torch.tensor(0.0).to(device)
        loss_flux = Loss_flux_img(img) if imgflux_weight > 0 else torch.tensor(0.0).to(device)
        loss_visamp = Loss_logamp_img(visamp_true, visamp) if visamp_weight > 0 else torch.tensor(0.0).to(device)
        loss_cphase = Loss_cphase_img(cphase_true, cphase) if cphase_weight > 0 else torch.tensor(0.0).to(device)
        loss_camp = Loss_logca_img2(logcamp_true, logcamp) if camp_weight > 0 else torch.tensor(0.0).to(device)
        
        # F. Weighted Sum
        loss_data = camp_weight * loss_camp + cphase_weight * loss_cphase + visamp_weight * loss_visamp
        loss_prior = imgcrossentropy_weight * loss_cross_entropy + imgflux_weight * loss_flux + \
                     imgtsv_weight * loss_tsv + imgcenter_weight * loss_center + imgl1_weight * loss_l1
        
        loss = torch.mean(loss_data) + torch.mean(loss_prior) - logdet_weight * torch.mean(logdet)
        
        # G. Backprop
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(img_generator.parameters()) + list(logscale_factor.parameters()), args.clip)
        optimizer.step()
        
        # H. Log History
        loss_list.append(loss.detach().cpu().numpy())
        loss_cphase_list.append(torch.mean(loss_cphase).detach().cpu().numpy() if cphase_weight > 0 else 0)
        loss_logca_list.append(torch.mean(loss_camp).detach().cpu().numpy() if camp_weight > 0 else 0)
        loss_visamp_list.append(torch.mean(loss_visamp).detach().cpu().numpy() if visamp_weight > 0 else 0)
        loss_prior_list.append(torch.mean(loss_prior).detach().cpu().numpy())
        logdet_list.append(-torch.mean(logdet).detach().cpu().numpy() / (npix * npix))
        loss_flux_list.append(torch.mean(loss_flux).detach().cpu().numpy() if imgflux_weight > 0 else 0)
        loss_tsv_list.append(torch.mean(loss_tsv).detach().cpu().numpy() if imgtsv_weight > 0 else 0)
        loss_center_list.append(torch.mean(loss_center).detach().cpu().numpy() if imgcenter_weight > 0 else 0)
        loss_cross_entropy_list.append(torch.mean(loss_cross_entropy).detach().cpu().numpy() if imgcrossentropy_weight > 0 else 0)
        loss_l1_list.append(torch.mean(loss_l1).detach().cpu().numpy() if imgl1_weight > 0 else 0)
        
        print(f"epoch: {k:}, loss: {loss_list[-1]:.5f}, loss cphase: {loss_cphase_list[-1]:.5f}, "
              f"loss camp: {loss_logca_list[-1]:.5f}, loss visamp: {loss_visamp_list[-1]:.5f}, logdet: {logdet_list[-1]:.5f}")

    # 7. Compile Results
    loss_all = {
        'total': np.array(loss_list),
        'cphase': np.array(loss_cphase_list),
        'logca': np.array(loss_logca_list),
        'visamp': np.array(loss_visamp_list),
        'logdet': np.array(logdet_list),
        'flux': np.array(loss_flux_list),
        'tsv': np.array(loss_tsv_list),
        'center': np.array(loss_center_list),
        'mem': np.array(loss_cross_entropy_list),
        'l1': np.array(loss_l1_list)
    }
    
    return img_generator, logscale_factor, loss_all
```

Here is Section 7 of the tutorial.

---

## 7. Definition and Implementation of Evaluation Metrics

In this section, we define the evaluation pipeline used to assess the quality of the reconstructed images and the stability of the generative model. We will implement a comprehensive evaluation function that handles image generation, statistical analysis, ground truth comparison (RMSE), and latent space visualization (t-SNE).

To reproduce the evaluation logic, you must implement two specific functions: a helper for calculating error and a main driver function for the evaluation workflow.

### 7.1. Root Mean Square Error Calculation

The first component is a utility function to quantify the reconstruction error.

#### Function: `get_rmse_numpy`

**Purpose:**
This function calculates the Root Mean Square Error (RMSE) between a ground truth image and the computed result. It serves as a standard metric for pixel-wise fidelity.

**Implementation Logic:**
1.  **Difference Calculation:** Compute the element-wise difference between the `ground_truth` array and the `computed_result` array.
2.  **Squaring:** Square the differences to ensure positive values and penalize larger errors.
3.  **Mean:** Calculate the arithmetic mean of the squared differences.
4.  **Square Root:** Take the square root of the mean to return the error to the original unit scale.

**Signature:**
```python
def get_rmse_numpy(ground_truth, computed_result):
    # Returns: float
```

**Dependencies:**
- `numpy` (as `np`)

---

### 7.2. The Main Evaluation Workflow

The core of this section is the `evaluate_results` function. This function orchestrates the entire post-training analysis. It generates samples from the trained model, saves the model state, compares results against ground truth, and performs unsupervised clustering to detect multimodal solutions.

#### Function: `evaluate_results`

**Purpose:**
To generate a batch of images from the trained generator, save all relevant artifacts (model weights, loss history, raw image arrays), compute RMSE against a FITS ground truth file, and visualize the diversity of the generated samples using t-SNE and K-Means clustering.

**Arguments:**
- `args`: A configuration object (namespace) containing:
    - `npix`: Integer, image resolution (e.g., 64).
    - `n_flow`: Integer, number of flow layers.
    - `save_path`: String, directory path for saving outputs.
    - `model_form`: String, identifier for the model architecture.
    - `logdet`: Boolean/Float, flag or value related to the log-determinant estimator.
    - `impath`: String, file path to the ground truth FITS image.
- `img_generator`: The trained PyTorch generative model (must have a `reverse` method).
- `logscale_factor`: A learnable parameter object (must have a `forward` method returning a log-scale value).
- `loss_all`: A dictionary containing the training loss history.
- `device`: The PyTorch device object (CPU or CUDA).

**Implementation Steps (Reproducibility Guide):**

1.  **Directory Setup:**
    Check if `args.save_path` exists. If not, create it using `os.makedirs`.

2.  **Latent Sampling:**
    Generate a tensor of random noise `z_sample` from a standard normal distribution.
    - Shape: `(1024, npix * npix)`
    - Device: Must match the `device` argument.

3.  **Image Generation (Reverse Pass):**
    Pass `z_sample` through the generator's reverse mapping: `img_generator.reverse(z_sample)`.
    - Reshape the output to `(-1, npix, npix)`.

4.  **Physical Constraints Application:**
    The raw output of the flow model is unbounded. You must apply the physical constraints:
    - Retrieve the scale factor: `exp(logscale_factor.forward())`.
    - Apply Softplus activation: `torch.nn.Softplus()(img_samp)`.
    - Multiply by the scale factor.
    - Detach from the computation graph and convert to a NumPy array (`image`).

5.  **Artifact Archival:**
    Save the following files to `args.save_path` using specific naming conventions based on `args`:
    - `img_generator` state dictionary (via `torch.save`).
    - `logscale_factor` state dictionary (via `torch.save`).
    - The generated `image` array (via `np.save`).
    - The `loss_all` dictionary (via `np.save`).

6.  **RMSE Computation:**
    Attempt to load the ground truth FITS file specified in `args.impath`.
    - Use `astropy.io.fits` to open the file.
    - **Critical Preprocessing:** The FITS data usually requires flipping. Use `data[::-1]` and add a batch dimension via `np.expand_dims`.
    - **Resizing:** The generated image is often lower resolution than the ground truth. Upscale the generated `image` by a factor of 4 using `scipy.ndimage.zoom` (order=3 for cubic interpolation).
    - Calculate RMSE using `get_rmse_numpy`.
    - Wrap this block in a `try-except` structure to handle missing files gracefully.

7.  **Manifold Visualization (t-SNE):**
    Flatten the generated images into vectors of shape `(1024, npix*npix)`.
    - Initialize `sklearn.manifold.TSNE` with 2 components, perplexity 30, and 1000 iterations.
    - Fit and transform the data to get 2D coordinates (`X_embedded`).

8.  **Clustering (K-Means):**
    Perform K-Means clustering on the t-SNE embedding to identify distinct modes.
    - Initialize `sklearn.cluster.KMeans` with `n_clusters=2`.
    - Fit to `X_embedded` to obtain labels (0 or 1).

9.  **Cluster Visualization:**
    Create a scatter plot of the t-SNE results.
    - Color points Blue for Cluster 0 and Red for Cluster 1.
    - Save the figure as `tsne_cluster_plot.png`.

10. **Mode Statistics:**
    Calculate the pixel-wise Mean and Standard Deviation for the images belonging to Cluster 0 and Cluster 1 separately.
    - Resulting arrays: `img_mean1`, `img_std1`, `img_mean2`, `img_std2`.

11. **Statistical Plotting:**
    Generate a 2x2 subplot grid (`modes_plot.png`) visualizing the statistics:
    - Row 1: Mean and Std of Mode 1.
    - Row 2: Mean and Std of Mode 2.
    - **Visualization constraints:** Set `vmin=0` for all. Set `vmax=2.2e-2` for means and `vmax=2.2e-3` for standard deviations. Add colorbars to each subplot.

12. **Return:**
    Construct and return a dictionary containing: `rmse`, `images`, `img_mean_mode1`, `img_std_mode1`, `img_mean_mode2`, `img_std_mode2`, `tsne_embedding`, `cluster_labels`, and `loss_all`.

**Dependencies:**
- `os`, `numpy`, `torch`, `matplotlib.pyplot`
- `sklearn.manifold.TSNE`, `sklearn.cluster.KMeans`
- `scipy.ndimage.zoom`
- `astropy.io.fits` (implied usage within the try-block)

---

### 7.3. Code Implementation

Below is the complete code block combining these functions.

```python
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import astropy.io.fits # Required for FITS handling
from scipy.ndimage import zoom

def get_rmse_numpy(ground_truth, computed_result):
    """Compute RMSE between ground truth and computed result"""
    diff = ground_truth - computed_result
    squared_diff = np.square(diff)
    mean_squared_error = np.mean(squared_diff)
    return np.sqrt(mean_squared_error)

def evaluate_results(args, img_generator, logscale_factor, loss_all, device):
    """
    Evaluate the results of the inversion process.
    
    Args:
        args: Command line arguments (requires npix, n_flow, save_path, model_form, logdet, impath)
        img_generator: Trained image generator model (requires .reverse())
        logscale_factor: Trained scale factor (requires .forward())
        loss_all: Dictionary containing all loss histories
        device: PyTorch device
    
    Returns:
        results: Dictionary containing evaluation metrics and results
    """
    npix = args.npix
    n_flow = args.n_flow
    save_path = args.save_path
    
    # Create save directory if it doesn't exist
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # Generate samples for evaluation
    n_sample = 1024
    z_sample = torch.randn(n_sample, npix * npix).to(device=device)
    
    # Generate image samples
    img_samp, logdet = img_generator.reverse(z_sample)
    img_samp = img_samp.reshape((-1, npix, npix))
    
    # Apply scale factor and softplus for positivity constraint
    logscale_factor_value = logscale_factor.forward()
    scale_factor = torch.exp(logscale_factor_value)
    img = torch.nn.Softplus()(img_samp) * scale_factor
    image = img.detach().cpu().numpy()
    
    # Save models and results
    torch.save(img_generator.state_dict(), 
               save_path + '/generativemodel_' + args.model_form + 
               '_res{}flow{}logdet{}_closure_fluxcentermemtsv'.format(npix, n_flow, args.logdet))
    torch.save(logscale_factor.state_dict(), 
               save_path + '/generativescale_' + args.model_form + 
               '_res{}flow{}logdet{}_closure_fluxcentermemtsv'.format(npix, n_flow, args.logdet))
    np.save(save_path + '/generativeimage_' + args.model_form + 
            '_res{}flow{}logdet{}_closure_fluxcentermemtsv.npy'.format(npix, n_flow, args.logdet), 
            image.squeeze())
    np.save(save_path + '/loss_' + args.model_form + 
            '_res{}flow{}logdet{}_closure_fluxcentermemtsv.npy'.format(npix, n_flow, args.logdet), 
            loss_all)
    
    # Compute RMSE if ground truth is available
    gt_file_path = args.impath
    rmse_val = None
    try:
        with astropy.io.fits.open(gt_file_path) as hdul:
            # Flip data and add batch dimension
            ground_truth_image = np.expand_dims(hdul[0].data[::-1], axis=0)
        
        # Upscale result to match ground truth resolution (assumed 4x factor)
        result_upscaled = zoom(image, 4, order=3)
        rmse_val = get_rmse_numpy(ground_truth_image, result_upscaled)
        print(f"\nRMSE (computed with NumPy): {rmse_val}")
    except Exception as e:
        print(f"Could not compute RMSE: {e}")
    
    # t-SNE visualization and clustering
    X = image.reshape((-1, npix * npix))
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
    X_embedded = tsne.fit_transform(X)
    
    x = X_embedded[:, 0]
    y = X_embedded[:, 1]
    
    kmeans = KMeans(n_clusters=2, random_state=0).fit(X_embedded)
    
    # Plot t-SNE clusters
    plt.figure(figsize=(10, 6))
    plt.scatter(x[kmeans.labels_ == 0], y[kmeans.labels_ == 0], c='blue', marker='.', s=50)
    plt.scatter(x[kmeans.labels_ == 1], y[kmeans.labels_ == 1], c='red', marker='.', s=50)
    plt.xlabel('t-SNE Dimension #1', fontsize=16)
    plt.ylabel('t-SNE Dimension #2', fontsize=16)
    plt.savefig(save_path + '/tsne_cluster_plot.png')
    plt.close()
    
    # Compute mean and std of each mode
    img_mean1 = np.mean(image[kmeans.labels_ == 0], 0)
    img_std1 = np.std(image[kmeans.labels_ == 0], 0)
    img_mean2 = np.mean(image[kmeans.labels_ == 1], 0)
    img_std2 = np.std(image[kmeans.labels_ == 1], 0)
    
    # Plot mode statistics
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
    fig.savefig(save_path + '/modes_plot.png')
    plt.close()
    
    # Compile results
    results = {
        'rmse': rmse_val,
        'images': image,
        'img_mean_mode1': img_mean1,
        'img_std_mode1': img_std1,
        'img_mean_mode2': img_mean2,
        'img_std_mode2': img_std2,
        'tsne_embedding': X_embedded,
        'cluster_labels': kmeans.labels_,
        'loss_all': loss_all
    }
    
    return results
```