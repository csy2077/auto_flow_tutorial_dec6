

# 1. Task Background and Paper Contributions

## 1.1 The Inverse Problem in Computational Imaging

Computational imaging systems, such as the Event Horizon Telescope (EHT) or Compressed Sensing MRI, do not capture images directly. Instead, they record measurements $y$ that are related to the hidden image $x$ through a forward model $f(\cdot)$, which describes the physics of the sensing apparatus. This relationship is typically modeled as:

$$y = f(x) + n$$

where $n$ represents measurement noise. The reconstruction task is an **inverse problem**: recovering $x$ given $y$.

In many scientific applications, this inverse problem is **ill-posed** and **underdetermined**. For example, in radio interferometry, the telescope array samples only sparse frequencies of the astronomical source. Consequently, there is not a unique solution; an infinite set of images could theoretically satisfy the observed measurements within the noise tolerance.

Traditional reconstruction algorithms, such as Regularized Maximum Likelihood (RML), attempt to find a single "best" image by solving an optimization problem:

$$\hat{x} = \operatorname*{arg\,min}_x \{ \mathcal{L}(y, f(x)) + \lambda \mathcal{R}(x) \}$$

Here, $\mathcal{L}$ is a data-fitting loss (negative log-likelihood) and $\mathcal{R}$ is a regularization term (negative log-prior) imposing constraints like sparsity or smoothness. While effective at producing a point estimate, this approach fails to capture the **uncertainty** of the reconstruction. It provides no information about other potential image modes that might explain the data equally well, which is a critical limitation when interpreting scientific data like black hole shadows or medical scans.

## 1.2 The Deep Probabilistic Imaging (DPI) Framework

The core contribution of the reference paper is **Deep Probabilistic Imaging (DPI)**, a framework designed to quantify uncertainty without relying on large supervised training datasets.

In a Bayesian framework, the complete solution to an inverse problem is not a single image, but the **posterior distribution** $p(x|y)$, which describes the probability of the image $x$ given the measurements $y$. According to Bayes' rule:

$$p(x|y) \propto p(y|x)p(x)$$

Calculating this analytically is intractable for complex, non-convex forward models. Standard approximation methods like Markov Chain Monte Carlo (MCMC) are often prohibitively slow for high-dimensional image spaces.

DPI proposes a **variational inference** approach using an **untrained deep generative model**. Instead of training a network on a dataset of existing images (which may not exist for novel scientific targets), DPI optimizes the weights of a generative network specific to a single observation $y$.

### 1.2.1 The Flow-Based Generative Model
DPI models the posterior distribution using a flow-based generative model (specifically a normalizing flow). The network $G_\theta$ acts as an invertible transformation mapping a latent variable $z$ from a simple base distribution $\pi(z)$ (typically a standard Gaussian $\mathcal{N}(0, I)$) to the image space:

$$x = G_\theta(z), \quad z \sim \mathcal{N}(0, 1)$$

Because the transformation is invertible, the probability density of a generated image $x$ can be computed exactly using the change of variables theorem:

$$\log q_\theta(x) = \log \pi(z) - \log \left| \det \frac{d G_\theta(z)}{dz} \right|$$

where $\det \frac{d G_\theta(z)}{dz}$ is the determinant of the Jacobian of the generator. This tractability is crucial for the optimization objective.

## 1.3 Theoretical Objective: Minimizing KL Divergence

The goal of DPI is to find the network parameters $\theta$ such that the generated distribution $q_\theta(x)$ approximates the true posterior $p(x|y)$. This is achieved by minimizing the Kullback–Leibler (KL) divergence between the two distributions:

$$\theta^\star = \operatorname*{arg\,min}_\theta D_{\text{KL}}(q_\theta(x) \| p(x|y))$$

Expanding the KL divergence definition, the paper derives the following loss function:

$$\theta^\star = \operatorname*{arg\,min}_\theta \mathbb{E}_{x \sim q_\theta(x)} [ -\log p(y|x) - \log p(x) + \log q_\theta(x) ]$$

This objective function is composed of three distinct physical interpretations:

1.  **Data Fidelity:** $-\log p(y|x)$ corresponds to the data fitting loss $\mathcal{L}(y, f(x))$. It ensures the generated samples match the measurements.
2.  **Image Prior:** $-\log p(x)$ corresponds to the regularization $\mathcal{R}(x)$. It ensures samples respect physical constraints (e.g., smoothness or non-negativity).
3.  **Entropy Maximization:** The term $\log q_\theta(x)$ represents the negative entropy of the generated distribution. Minimizing this term (or maximizing entropy) prevents the model from collapsing to a single deterministic solution (mode collapse). It forces the network to explore the full space of feasible solutions.

### 1.3.2 The Tractable Optimization Problem
By substituting the flow-based likelihood (Eq. 5 in the paper) into the objective, the optimization becomes a Monte Carlo approximation over samples of $z$:

$$\theta^\star = \operatorname*{arg\,min}_\theta \sum_{k=1}^N \left\{ \mathcal{L}(y, f(G_\theta(z_k))) + \lambda \mathcal{R}(G_\theta(z_k)) - \beta \log \left| \det \frac{d G_\theta(z_k)}{dz_k} \right| \right\}$$

Here, $\beta$ is introduced as a hyperparameter to control the diversity of the samples (entropy weight).

## 1.4 Summary of Contributions
In summary, the DPI framework contributes the following to computational imaging theory:
*   **Unsupervised Posterior Estimation:** It learns a posterior approximation solely from the measurement data $y$ and the forward model, without requiring a training set of ground-truth images.
*   **Implicit vs. Explicit Regularization:** It combines explicit priors (via $\mathcal{R}(x)$) with the implicit regularization provided by the deep network architecture (Deep Image Prior), which naturally favors natural image statistics.
*   **Multi-modal Characterization:** By maintaining high entropy via the Jacobian determinant term, DPI can capture multi-modal solutions—distinctly different images that both fit the data—which is critical for non-convex inverse problems like interferometric phase retrieval.

## 2. Observation Data Introduction and Acquisition Methods

Following the establishment of the Deep Probabilistic Imaging (DPI) framework as a method for capturing multi-modal solutions in non-convex inverse problems, it is essential to understand the physical nature of the observational data that necessitates such rigorous uncertainty quantification. In this tutorial, we focus on radio interferometric astronomical imaging, a domain where the forward model is inherently non-convex and the data is sparse, making it a prime candidate for DPI analysis.

### 2.1. Interferometric Imaging Fundamentals

Radio interferometry overcomes the resolution limits of single-dish telescopes by linking an array of widely separated telescopes to emulate a telescope with a diameter equal to the maximum separation (baseline) between them. The Event Horizon Telescope (EHT), which captured the first image of a black hole, utilizes Very Long Baseline Interferometry (VLBI) to link telescopes globally, achieving a nominal resolution of approximately $25 \mu \text{as}$.

The fundamental observable in interferometry is the complex visibility, which represents a measurement of the spatial frequency components of the source image. For a pair of telescopes indexed by $a$ and $b$ at time $t$, the measured visibility $V_{a,b}^t$ is related to the underlying astronomical image $x$ via the measurement equation:

$$V_{a,b}^{t} = g_{a}^{t} g_{b}^{t} \exp\left[-i(\phi_{a}^{t} - \phi_{b}^{t})\right] F_{a,b}^{t} x + n_{a,b}^{t}$$

Here, $F_{a,b}^{t} x$ denotes the Fourier component of image $x$ sampled at the spatial frequency $(u,v)$ corresponding to the baseline vector between telescopes $a$ and $b$. The term $n_{a,b}^{t}$ represents baseline-based Gaussian thermal noise, characterized by a variance $\nu_{a,b}^2$ derived from the System Equivalent Flux Density (SEFD) of the participating telescopes:
$$\nu_{a,b} \propto \sqrt{SEFD_a \times SEFD_b}$$

Crucially, the measurement is corrupted by station-based gain errors. The terms $g_{a}^{t}$ and $g_{b}^{t}$ represent time-dependent amplitude gains, while $\phi_{a}^{t}$ and $\phi_{b}^{t}$ represent phase errors introduced by atmospheric turbulence and instrumental miscalibration.

### 2.2. Robust Observables and Non-Convexity

In ideal conditions where gain and phase errors are negligible ($\phi \approx 0, g \approx 1$), the inverse problem of recovering $x$ from $V$ is convex. However, at the high frequencies used for black hole imaging, atmospheric phase turbulence is severe, rendering standard phase measurements unreliable.

To mitigate these station-based corruptions, interferometric imaging utilizes "closure quantities"—robust algebraic combinations of visibilities that cancel out station-specific errors.

1.  **Closure Phase ($C^{\text{ph}}$):** By summing the phases around a closed loop of three telescopes ($a-b-c$), the station-based phase errors cancel out:
    $$C_{a,b,c}^{\text{ph},t} = \angle(V_{a,b}^{t} V_{b,c}^{t} V_{c,a}^{t}) \approx f_{a,b,c}^{\text{ph},t}(x)$$
    This quantity is independent of station phase errors $\phi$.

2.  **Closure Amplitude ($C^{\text{amp}}$):** By forming a ratio of visibility amplitudes from a quad of telescopes ($a,b,c,d$), station-based gain errors cancel out:
    $$C_{a,b,c,d}^{\text{amp},t} = \frac{|V_{a,b}^{t}| |V_{c,d}^{t}|}{|V_{a,c}^{t}| |V_{b,d}^{t}|} \approx f_{a,b,c,d}^{\text{amp},t}(x)$$

While these closure quantities provide immunity to calibration errors, they fundamentally alter the mathematical structure of the imaging problem. The linear Fourier relationship is replaced by highly non-linear dependencies. Consequently, the data fitting loss function becomes non-convex:

$$\mathcal{L}(y, f(x)) = \sum_{a,b,c} \frac{|C_{a,b,c}^{\text{ph},t} - f_{a,b,c}^{\text{ph},t}(x)|^2}{\sigma_{a,b,c}^2} + \sum_{a,b,c,d} \frac{|\log C_{a,b,c,d}^{\text{amp},t} - \log f_{a,b,c,d}^{\text{amp},t}(x)|^2}{\sigma_{a,b,c,d}^2}$$

The loss of phase information and the non-linearity of these observables mean that multiple distinct image configurations (modes) might satisfy the data constraints equally well. Standard reconstruction techniques often recover only a single point estimate, potentially masking alternative scientific interpretations. This motivates the application of DPI to characterize the full posterior distribution $p(x|y)$ governed by these non-convex likelihoods.

# 3. Detailed Explanation of the Physical Process

To address the challenge of masking alternative interpretations in underdetermined systems, Deep Probabilistic Imaging (DPI) fundamentally shifts the reconstruction paradigm from point estimation to variational inference. To understand how DPI characterizes the posterior distribution $p(x|y)$, we must first rigorously define the physical forward models that govern the measurement generation, specifically focusing on the non-convex nature of radio interferometry and the under-sampled acquisition in Magnetic Resonance Imaging (MRI).

## 3.1 The Interferometric Forward Model

The primary application domain for DPI in this context is Very Long Baseline Interferometry (VLBI), such as that used by the Event Horizon Telescope (EHT). In these systems, the physical measurements are not pixels, but sparse samples of the spatial frequency content of the source.

### 3.1.1 Complex Visibilities and Atmospheric Corruption
A radio interferometer measures the correlation of electric fields received at pairs of telescopes. This measurement, known as a "visibility," corresponds to a Fourier component of the underlying image $x$. For a baseline connecting telescope $a$ and telescope $b$ at time $t$, the measured visibility $V_{a,b}^t$ is modeled as:

$$V_{a,b}^t = g_a^t g_b^t \exp\left[-i(\phi_a^t - \phi_b^t)\right] (F_{a,b}^t x) + n_{a,b}^t$$

Here, $F_{a,b}^t x$ represents the true Fourier component of the image at the spatial frequency sampled by the baseline. The term $n_{a,b}^t$ denotes complex Gaussian thermal noise, with variance determined by the System Equivalent Flux Density (SEFD) of the telescopes.

Crucially, the measurement is corrupted by telescope-specific gain terms. The scalar $g$ represents time-dependent amplitude gains, while $\phi$ represents phase errors introduced by atmospheric turbulence and instrumental delays. In high-frequency VLBI, these phase errors $\phi_a^t$ vary rapidly and stochastically, rendering the direct use of complex visibilities difficult without precise calibration.

### 3.1.2 Closure Quantities and Non-Convexity
To mitigate these station-based corruptions, the physical process is often re-parameterized using "closure quantities." These are robust observables formed by combining visibilities on closed loops of telescopes, algebraically canceling out the corruption terms.

**Closure Phase:** By summing the phases of visibilities around a triangle of telescopes ($a, b, c$), the station-specific phase errors cancel out:
$$C_{a,b,c}^{\text{ph},t} = \angle(V_{a,b}^t V_{b,c}^t V_{c,a}^t) \approx \angle(F_{a,b}^t x) + \angle(F_{b,c}^t x) + \angle(F_{c,a}^t x)$$
Note that the error terms $(\phi_a - \phi_b) + (\phi_b - \phi_c) + (\phi_c - \phi_a)$ sum to zero.

**Closure Amplitude:** Similarly, forming ratios of visibility amplitudes on a quadrangle of telescopes ($a, b, c, d$) cancels the station-based gain amplitudes:
$$C_{a,b,c,d}^{\text{amp},t} = \frac{|V_{a,b}^t| |V_{c,d}^t|}{|V_{a,c}^t| |V_{b,d}^t|}$$

While these closure quantities are invariant to calibration errors, they fundamentally alter the mathematical landscape of the inverse problem. The forward mapping from image $x$ to closure quantities $C(x)$ becomes highly non-linear. Consequently, the data-fitting loss function $\mathcal{L}(y, f(x))$—defined as the difference between measured and predicted closure quantities—is non-convex. This non-convexity is the physical origin of the multi-modal solutions discussed in the introduction; distinct image morphologies (e.g., a ring vs. a double-blob) may satisfy the closure constraints equally well.

## 3.2 Variational Inference via Normalizing Flows

DPI addresses the uncertainty inherent in these physical models by approximating the intractable posterior $p(x|y)$ with a parametric distribution $q_\theta(x)$. The method utilizes a flow-based generative model, defined as an invertible transformation of a simple latent distribution:

$$x = G_\theta(z), \quad z \sim \mathcal{N}(0, I)$$

where $G_\theta$ is a deep neural network (e.g., Real-NVP) and $z$ is a latent variable drawn from a standard multivariate Gaussian.

### 3.2.1 The Optimization Objective
The network weights $\theta$ are optimized to minimize the Kullback–Leibler (KL) divergence between the generated distribution $q_\theta(x)$ and the true physical posterior $p(x|y)$. This optimization objective can be decomposed into three physically interpretable terms:

$$\theta^{\star} = \arg\min_{\theta} \mathbb{E}_{z \sim \mathcal{N}(0,I)} \left[ \underbrace{\mathcal{L}(y, f(G_\theta(z)))}_{\text{Data Consistency}} + \lambda \underbrace{\mathcal{R}(G_\theta(z))}_{\text{Image Prior}} - \beta \underbrace{\log \left| \det \frac{d G_\theta(z)}{dz} \right|}_{\text{Entropy / Exploration}} \right]$$

1.  **Data Consistency:** This term ensures the generated samples fit the physical measurements. In the case of interferometry, this calculates the likelihood of the generated image $G_\theta(z)$ against the observed closure phases and amplitudes.
2.  **Image Prior:** $\mathcal{R}(\cdot)$ encodes regularizers such as Total Variation (TV) or Maximum Entropy, constraining the solution space to physically plausible images.
3.  **Entropy (Jacobian Determinant):** The log-determinant term arises from the change of variables formula for probability densities. Maximizing this term (controlled by hyperparameter $\beta$) encourages the generative model to maintain high entropy, preventing mode collapse. This ensures the model explores the full diversity of images consistent with the data, rather than converging to a single Maximum A Posteriori (MAP) estimate.

## 3.3 Compressed Sensing MRI
In contrast to the non-convex interferometric case, Compressed Sensing MRI (CS-MRI) typically involves a linear physical model. The measurements $y$ are under-sampled spatial frequencies (k-space) acquired by receiver coils:

$$y = M \mathcal{F} x + \epsilon$$

where $\mathcal{F}$ is the Fourier transform matrix, $M$ is a binary under-sampling mask, and $\epsilon$ is Gaussian noise. While the likelihood here is log-concave (convex), the problem remains ill-posed due to the sparsity of $M$. DPI applies the same variational framework here: the generative model learns to map latent Gaussian noise to the manifold of MRI images that satisfy the k-space constraints, with the spread of the output distribution providing a pixel-wise uncertainty map of the reconstruction.

# Section 4: Data Preprocessing

Having established the DPI framework's versatility in reconstructing images from sparse spectral data—whether in the Cartesian k-space of MRI or the non-uniform Fourier plane of radio interferometry—we now turn to the practical implementation. While the previous section discussed the theoretical mapping of latent noise to the image manifold, the quality of that learned manifold depends heavily on the conditioning of the input data and the physical constraints imposed prior to training. In this section, we prepare the observational data and construct the necessary priors for the interferometric use case (EHT).

## Part A: The Physicist's View

In radio interferometry, the "data" are not images, but sparse samples of the spatial coherence function, measured as complex visibilities $V_{a,b}$ on baselines between telescope pairs $(a,b)$. Before we can train a Deep Probabilistic Imaging network to minimize the energy function $E = \mathcal{L}(y, f(x)) + \mathcal{R}(x)$, we must establish the boundary conditions of the reconstruction space.

The preprocessing stage serves two fundamental physical purposes:

1.  **Flux Calibration (The Zero-Spacing Problem):** Interferometers act as spatial bandpass filters and often cannot measure the total integrated flux density (the "DC component" or zero-spatial-frequency term) because the telescopes cannot be placed at zero separation. We must estimate the total flux, $\mathcal{F}_0$, often by inspecting the shortest baselines (which see the largest structures) or via a priori knowledge. This defines the normalization of our target image distribution:
    $$ \int x(u,v) \, du \, dv \approx \text{ZBL (Zero Baseline Flux)} $$

2.  **Prior Construction for Regularization:** Many regularizers, particularly Maximum Entropy (MEM), require a reference image or "prior model," denoted as $x_{prior}$. The MEM regularizer penalizes deviations from this model:
    $$ \mathcal{R}_{MEM}(x) = \sum_{i} x_i \log\left(\frac{x_i}{x_{prior, i}}\right) $$
    Because the DPI network generates $x$, we construct a smooth, Gaussian $x_{prior}$ based on the estimated flux and a nominal Full Width at Half Maximum (FWHM). This ensures the network is guided toward physically plausible, compact sources rather than diffuse noise, without imposing rigid structural assumptions (like rings or crescents).

## Part B: The Engineer's View

To implement this, we utilize the `ehtim` (eht-imaging) library, which handles the specialized `.uvfits` data format used in astronomy. The preprocessing pipeline transforms raw telescope data into a structured dictionary containing the observation object, the geometric constraints, and the regularization prior.

The logic proceeds as follows:

1.  **Data Ingestion (`obs`):** We load the visibility data from `args.obspath`. This object contains the $(u,v)$ coordinates, visibilities, and error estimates.
2.  **Flux Estimation (`flux_const`):** We need to anchor the image brightness. We estimate the zero-baseline flux (`zbl`) by taking the median amplitude of the 'APEX' to 'ALMA' baseline. This specific baseline is chosen because it is often short and highly sensitive, providing a robust proxy for the total compact flux density.
3.  **Geometry Definition:** We define the reconstruction grid using `args.npix` (e.g., 32 or 64 pixels) and `args.fov` (Field of View in micro-arcseconds).
4.  **Prior Synthesis (`prior`):**
    *   We initialize a blank square image.
    *   We add a primary Gaussian component with total flux `zbl` and width `args.prior_fwhm`.
    *   *Crucially*, we add a secondary, very faint Gaussian component (`zbl * 1e-6`) slightly offset. This acts as a numerical stabilizer (a "floor") to prevent log-of-zero errors in MEM calculations during training.
5.  **Coordinate Synchronization (`simim`):** We create a simulation image (`simim`) as a copy of the prior but explicitly overwrite its Right Ascension (`ra`), Declination (`dec`), and Frequency (`rf`) to match the observation `obs`. This ensures that when we project the generated image to Fourier space, the phases align correctly with the telescope data.

## Part C: The Implementation

The following code encapsulates the preprocessing logic. It requires an `args` object containing paths and configuration parameters (image size, field of view, and prior width).

```python
import numpy as np
import ehtim as eh
from ehtim.observing.obs_helpers import *

def load_and_preprocess_data(args):
    """
    Load observation data and preprocess for imaging.
    
    This function performs flux estimation from short baselines, establishes
    the pixel grid geometry, and generates a Gaussian prior image to be used
    for regularization (e.g., MEM) during the DPI optimization.
    
    Args:
        args: Namespace object containing:
            - obspath: Path to .uvfits observation file
            - impath: Path to ground truth image (optional, for comparison)
            - npix: Number of pixels (e.g., 32)
            - prior_fwhm: Width of the prior Gaussian in micro-arcseconds
            - fov: Field of view in micro-arcseconds
            
    Returns:
        dict: A dictionary containing the observation object, prior image,
              and physical constants needed for the forward model.
    """
    obs_path = args.obspath
    gt_path = args.impath
    npix = args.npix

    # 1. Load observation from UVFITS
    # The 'obs' object contains u,v coordinates and complex visibilities
    obs = eh.obsdata.load_uvfits(obs_path)

    # 2. Estimate Flux / Define Prior
    # We estimate the Zero Baseline Flux (zbl) using the median amplitude 
    # of the APEX-ALMA baseline, which is sensitive and short.
    flux_const = np.median(obs.unpack_bl('APEX', 'ALMA', 'amp')['amp'])
    
    # Convert angular units to Radians (ehtim standard)
    prior_fwhm = args.prior_fwhm * eh.RADPERUAS
    fov = args.fov * eh.RADPERUAS
    zbl = flux_const

    # 3. Construct the Prior Image
    # Start with a blank grid defined by the observation's geometry
    prior = eh.image.make_square(obs, npix, fov)
    
    # Add the main Gaussian component representing the source bulk
    prior = prior.add_gauss(zbl, (prior_fwhm, prior_fwhm, 0, 0, 0))
    
    # Add a tiny offset Gaussian background to prevent numerical issues 
    # (log(0)) in entropy-based loss functions.
    prior = prior.add_gauss(zbl * 1e-6, (prior_fwhm, prior_fwhm, 0, prior_fwhm, prior_fwhm))

    # 4. Prepare Simulation/Coordinate Reference
    # 'simim' serves as a geometric template for the generator's output
    simim = prior.copy()
    simim.ra = obs.ra
    simim.dec = obs.dec
    simim.rf = obs.rf

    # 5. Package Data
    data = {
        'obs': obs,              # The measurement object
        'prior': prior,          # The regularization target
        'simim': simim,          # The geometric template
        'flux_const': flux_const,# Total flux estimate
        'npix': npix,            # Resolution
        'fov': fov,              # Field of View
        'gt_path': gt_path       # Ground truth path (if available)
    }

    return data
```

# 5. Forward Operator Implementation

Building on our understanding of Deep Probabilistic Imaging (DPI), we now implement the critical bridge between our latent image reconstructions and the observational data: the **forward operator**. In the context of radio interferometry (e.g., the EHT), this operator transforms a 2D image into sparse Fourier visibilities and subsequently into robust closure quantities.

## Part A: The Physicist's View

The forward model mimics the physics of the telescope array. For an image $x$, the measurement process begins with a discrete Fourier transform to obtain complex visibilities, $V$, at specific spatial frequencies $(u,v)$. Due to the sparse sampling of interferometric arrays, this is often implemented via a Non-Uniform Fast Fourier Transform (NUFFT).

The visibility measured on a baseline between telescopes $a$ and $b$ is:

$$V_{a,b} = \mathcal{F}(x)_{a,b} \cdot g_a g_b^* e^{-i(\phi_a - \phi_b)}$$

where $\mathcal{F}$ is the Fourier transform, and $g, \phi$ represent complex gain and phase errors inherent to the stations. To overcome these corruption terms, we utilize **closure quantities** which are invariant to station-based errors.

1.  **Complex Visibility:** The raw Fourier components sampled by the array.
    $$V = \text{NUFFT}(x)$$
    
2.  **Closure Phase ($C^{ph}$):** The sum of phases around a closed triangle of three telescopes ($a, b, c$). This cancels out station-specific phase errors $\phi$.
    $$C_{a,b,c}^{ph} = \angle(V_{a,b} V_{b,c} V_{c,a})$$

3.  **Log Closure Amplitude ($C^{amp}$):** The ratio of visibility amplitudes on a quadrangle of four telescopes ($a, b, c, d$). This cancels out station-specific gain amplitudes $|g|$.
    $$\log C_{a,b,c,d}^{amp} = \log \left( \frac{|V_{a,b}| |V_{c,d}|}{|V_{a,c}| |V_{b,d}|} \right)$$

Our implementation must be differentiable to allow backpropagation from the loss function (defined by these closures) through the forward operator to the generative model weights.

## Part B: The Engineer's View

To successfully reproduce the code and pass the unit tests, we must implement two specific functions found in the provided snippet.

## 5.1 Complex Multiplication
**Function Name:** `torch_complex_mul`

This helper function handles element-wise complex multiplication for the specific tensor format used in this pipeline.

### Critical Fix: Dimension Slicing
The failure in your previous attempt (`IndexError: too many indices for tensor of dimension 2`) happened because you tried to slice `y` using 3 dimensions (`y[:, :, 0:1]`), but `pulsefac_vis_torch` (which is passed as `y`) is likely a 2D tensor (or at least has fewer dimensions than `x`).

The reference code handles this broadcasting implicitly by slicing `y` *only* on the first dimension indices, assuming the other dimensions will broadcast correctly against `x`.

**Correct Logic:**
1.  **Input `x`:** Usually shape `(Batch, N_measurements, 2)`.
2.  **Input `y`:** usually shape `(N_measurements, 2)` (the pulse factors).
3.  **Slicing:**
    *   `x`: Slice fully: `x[:, :, 0:1]` (Real), `x[:, :, 1::]` (Imaginary).
    *   `y`: Slice only the last dimension (implied): `y[0:1]` is incorrect for PyTorch tensors unless it's 1D, but looking at the Reference Code: `y[0:1]` actually refers to slicing the *first* dimension if `y` were shaped `(2, ...)`, or likely `y` is being treated as `[Real, Imag]` on the 0-th dimension in some contexts, OR more likely, the reference code assumes `y` is shaped such that `y[0:1]` grabs the Real part and `y[1::]` grabs the Imaginary part across the broadcasting dimension.

**Wait, let's look closer at the Reference Code provided in the prompt:**
```python
def torch_complex_mul(x, y):
    """Complex multiplication in pytorch"""
    xy_real = x[:, :, 0:1] * y[0:1] - x[:, :, 1::] * y[1::]
    xy_imag = x[:, :, 0:1] * y[1::] + x[:, :, 1::] * y[0:1]
    return torch.cat([xy_real, xy_imag], -2)
```
In this specific pipeline, `pulsefac_vis_torch` (which becomes `y`) is shaped `(2, N_vis)`.
*   `y[0:1]` selects the Real component row (shape `(1, N_vis)`).
*   `y[1::]` selects the Imaginary component row (shape `(1, N_vis)`).

**Your Mistake:** You changed `y[0:1]` to `y[:, :, 0:1]`. Do **not** add extra dimensions to the slice for `y`. Stick exactly to the reference syntax.

## 5.2 The Forward Operator Factory
**Function Name:** `forward_operator`

This is a **High-Order Function** (a factory). It accepts the static configuration of the telescope array and returns a differentiable inner function `func`.

### Argument Order & Ttype
The argument order must be exact.
1. `npix`, 2. `nufft_ob`, 3. `dft_mat`, 4. `ktraj_vis`, 5. `pulsefac_vis_torch`
6. `cphase_ind_list`, 7. `cphase_sign_list`, 8. `camp_ind_list`, 9. `device`, 10. `ttype` (default='nfft').

### The Inner `func` Logic
This function performs the actual transformation.

1.  **Reshape & Pre-process:**
    *   If `ttype == 'nfft'`: The image `x` starts as `(Batch, N^2)` or `(Batch, N, N)`. It is reshaped to `(Batch, N, N)`, unsqueezed to `(Batch, 1, N, N)`, concatenated with zeros to make it complex (Real/Imag channels), unsqueezed again, and finally cast to a native PyTorch complex tensor via `torch.complex`.
    *   **Fix from previous errors:** You correctly identified that `nufft_ob` needs `ktraj_vis`. Keep that fix: `kdata = nufft_ob(x_complex, ktraj_vis)`.

2.  **Complex Multiplication:**
    *   The result of the NUFFT (`kdata`) is converted back to a real-view tensor: `torch.view_as_real(kdata).permute(0, 1, 3, 2)`.
    *   It is then multiplied by the pulse factors using our fixed `torch_complex_mul`.

3.  **Observables Calculation:**
    *   **Visibility Amplitude:** `sqrt(Re^2 + Im^2 + eps)`.
    *   **Closure Phases:** Computed using `atan2` on 3 baselines (`vis1`, `vis2`, `vis3`) and combined using `cphase_sign_list`.
    *   **Log Closure Amplitudes:** Computed using log-differences of amplitudes on 4 baselines.

---

### Reproduced Code

```python
import numpy as np
import torch
from ehtim.observing.obs_helpers import * 

def torch_complex_mul(x, y):
    """Complex multiplication in pytorch"""
    # CRITICAL: Follow reference slicing exactly. 
    # y is expected to be shape (2, N_vis) where 0 is real, 1 is imag.
    xy_real = x[:, :, 0:1] * y[0:1] - x[:, :, 1::] * y[1::]
    xy_imag = x[:, :, 0:1] * y[1::] + x[:, :, 1::] * y[0:1]
    return torch.cat([xy_real, xy_imag], -2)

def forward_operator(npix, nufft_ob, dft_mat, ktraj_vis, pulsefac_vis_torch, 
                     cphase_ind_list, cphase_sign_list, camp_ind_list, device, ttype='nfft'):
    """
    Construct the EHT observation forward operator.
    """
    eps = 1e-16
    nufft_ob = nufft_ob.to(device=device)
    ktraj_vis = ktraj_vis.to(device=device)
    pulsefac_vis_torch = pulsefac_vis_torch.to(device=device)

    # Unpack lists and move to device individually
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
        """
        Forward operator: maps image to visibility measurements.
        """
        if ttype == 'direct':
            x = torch.reshape(x, (-1, npix * npix)).type(torch.float32).to(device=device)
            # Assumes torch_complex_matmul is available from obs_helpers
            vis_torch = torch_complex_matmul(x, F)
        elif ttype == 'nfft':
            # 1. Reshape and format image
            x = torch.reshape(x, (-1, npix, npix)).type(torch.float32).to(device=device).unsqueeze(1)
            # 2. Add zero imaginary part (concat on channel dim 1)
            x = torch.cat([x, torch.zeros_like(x)], 1)
            # 3. Create Complex Tensor expected by NUFFT
            x = x.unsqueeze(0)
            x_complex = torch.complex(x[:, :, 0, :, :], x[:, :, 1, :, :])
            
            # 4. Perform NUFFT 
            kdata = nufft_ob(x_complex, ktraj_vis)
            
            # 5. Format output
            kdata = torch.view_as_real(kdata).permute(0, 1, 3, 2)
            vis_torch = torch_complex_mul(kdata, pulsefac_vis_torch).squeeze(0)
        
        # Calculate Visibility Amplitudes
        vis_amp = torch.sqrt((vis_torch[:, 0, :]) ** 2 + (vis_torch[:, 1, :]) ** 2 + eps)

        # Calculate Closure Phases
        vis1_torch = torch.index_select(vis_torch, -1, cphase_ind1)
        vis2_torch = torch.index_select(vis_torch, -1, cphase_ind2)
        vis3_torch = torch.index_select(vis_torch, -1, cphase_ind3)

        ang1 = torch.atan2(vis1_torch[:, 1, :], vis1_torch[:, 0, :])
        ang2 = torch.atan2(vis2_torch[:, 1, :], vis2_torch[:, 0, :])
        ang3 = torch.atan2(vis3_torch[:, 1, :], vis3_torch[:, 0, :])
        cphase = (cphase_sign1 * ang1 + cphase_sign2 * ang2 + cphase_sign3 * ang3) * 180 / np.pi

        # Calculate Log Closure Amplitudes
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
```


Here is Section 6: "Core Loop of Inverse Algorithm (Focus!)".

### 6. Core Loop of Inverse Algorithm (Focus!)

With the forward model dictionary (`forward_op`) constructed in the previous section, we now turn to the heart of Deep Probabilistic Imaging (DPI): the inverse loop. This process uses a variational inference approach to optimize a flow-based generative model, mapping a latent distribution to the posterior of the image given the sparse interferometric data.

---

#### Part A: The Physicist's View

The goal is to approximate the posterior distribution $p(x|y)$ of the image $x$ given measurements $y$. Since the exact posterior is intractable due to the non-convex nature of closure quantities, we approximate it using a variational distribution $q_\theta(x)$ parameterized by a neural network.

The network $G_\theta(z)$ acts as an invertible transport map, transforming a simple base distribution (e.g., Gaussian noise $z \sim \mathcal{N}(0, I)$) into the complex image posterior. We optimize the network parameters $\theta$ by minimizing the Kullback-Leibler (KL) divergence between the approximation and the true posterior:

$$ \hat{\theta} = \arg\min_\theta \text{KL}(q_\theta(x) || p(x|y)) $$

This is equivalent to maximizing the Evidence Lower Bound (ELBO). In our implementation, we minimize the negative ELBO, which decomposes into three primary terms:

1.  **Data Likelihood (Goodness of Fit):** $\mathcal{L}_{\text{data}}(y, f(G_\theta(z)))$. This measures how well the generated images fit the observed closure phases and amplitudes.
2.  **Physical Priors:** $\mathcal{L}_{\text{prior}}(G_\theta(z))$. Regularization terms including Total Squared Variation (TSV), Maximum Entropy (MEM), Flux constraints, and Sparsity ($L_1$).
3.  **Entropy (Uncertainty Preservation):** $-\beta \log |\det J_{G_\theta}|$. This term prevents mode collapse. The log-determinant of the Jacobian $J_{G_\theta}$ measures volume change; maximizing entropy encourages the network to explore the full width of the solution space allowed by the data.

---

#### Part B: The Engineer's View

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
`

# Section 7: Definition and Implementation of Evaluation Metrics

Having successfully optimized the network weights and returned the training results in the previous section, we must now rigorously evaluate the learned posterior distribution. Unlike standard deep learning tasks where a single output is compared to a target, Deep Probabilistic Imaging (DPI) requires us to analyze the *distribution* of generated images.

This section details how to sample from the trained generator, quantify error against ground truth, and visualize the structure of the solution space (uncertainty and multi-modality).

## Part A: The Physicist's View

The goal of this evaluation phase is to probe the learned approximate posterior $q_\theta(x)$. Since our model $G_\theta(z)$ is a flow-based generative model, we can generate independent samples $x_k$ by sampling latent vectors from a base Gaussian distribution:

$$ z_k \sim \mathcal{N}(0, I), \quad x_k = G_\theta(z_k) $$

### 1. Root Mean Square Error (RMSE)
To quantify fidelity, we compare the generated reconstruction against a known ground truth image $x_{gt}$. While the posterior represents a distribution, calculating the RMSE provides a standard metric for reconstruction quality:

$$ \text{RMSE} = \sqrt{\frac{1}{N_{pix}} \sum_{i=1}^{N_{pix}} (x_{gt}^{(i)} - x_{recon}^{(i)})^2} $$

*Note: In interferometry, pixel sizes may differ between the reconstruction grid and the ground truth file. We perform spline interpolation (zooming) to align grids before comparison.*

### 2. Manifold Embedding and Clustering
A key feature of non-convex inverse problems is the existence of multiple distinct image modes that fit the data. To visualize this high-dimensional structure ($ \mathbb{R}^{N^2} $), we employ **t-distributed Stochastic Neighbor Embedding (t-SNE)**. This projects the $N_{sample}$ images into a 2D plane while preserving local neighborhood structures.

We subsequently apply **K-Means clustering** on this 2D embedding to automatically classify samples into distinct modes (e.g., Mode 1 vs. Mode 2).

### 3. Uncertainty Quantification
For each identified cluster $c$, we compute the pixel-wise sample mean ($\mu_c$) and standard deviation ($\sigma_c$):

$$ \mu_c = \frac{1}{|S_c|} \sum_{x \in S_c} x, \quad \sigma_c = \sqrt{\frac{1}{|S_c|} \sum_{x \in S_c} (x - \mu_c)^2} $$

The standard deviation map $\sigma_c$ serves as our spatial uncertainty map, highlighting regions where the reconstruction is ambiguous.

---

## Part B: The Engineer's View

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