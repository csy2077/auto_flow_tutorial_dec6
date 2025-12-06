

# 4. Data Preprocessing

Having established the theoretical foundation of Deep Probabilistic Imaging (DPI) and the flow-based generative model architecture, we now turn our attention to the practical ingestion of interferometric data. Before the network can learn a posterior distribution, the raw visibility data must be loaded, calibrated, and paired with physical priors that constrain the solution space.

## Part A: The Physicist's View

In radio interferometry, our raw observables are complex visibilities, $V_{a,b}$, measured between telescope pairs. For the Event Horizon Telescope (EHT), these measurements are sparse samples of the image's Fourier transform. To initialize our reconstruction and define regularization terms (such as Maximum Entropy), we require two key components: the observed data and a "prior" image estimate.

**1. Zero-Baseline Flux Estimation**
The total flux density of the source, $S_{total}$, corresponds to the visibility amplitude at zero spatial frequency, $|V(0,0)|$. Since we rarely sample $(u,v)=(0,0)$ directly, we approximate this using the shortest available baseline. For EHT observations of M87 or Sgr A*, the baseline between ALMA and APEX is sufficiently short that it "sees" the majority of the compact flux structure. We estimate the total flux $S_{est}$ as:

$$ S_{est} \approx \text{median}(|V_{\text{ALMA-APEX}}|) $$

**2. Constructing the Prior Image**
For regularizers like the Maximum Entropy Method (MEM), we need a prior image, $I_{prior}$, to define the entropic reference. We model this as a symmetric Gaussian distribution centered in the field of view (FOV), with a Full Width at Half Maximum (FWHM) determined by the nominal resolution of the array:

$$ I_{prior}(x,y) = \mathcal{G}(x,y; S_{est}, \sigma_{FWHM}) + \epsilon $$

Here, $\epsilon$ represents a negligible Gaussian perturbation (flux $\approx 10^{-6} S_{est}$) added to ensure numerical stability (preventing $\log(0)$ errors) in the network's loss function.

---

## Part B: The Engineer's View

To implement the preprocessing pipeline, we will use the `ehtim` (eht-imaging) library. We need to build a function `load_and_preprocess_data` that accepts a configuration object (`args`) and returns a dictionary containing the observation object and the initialized prior images.

**Implementation Blueprint:**

1.  **Argument Extraction**:
    *   Retrieve the observation file path from `args.obspath`.
    *   Retrieve the ground truth image path (if available for synthetic tests) from `args.impath`.
    *   **Crucial**: Retrieve the image dimension `npix` explicitly from `args.npix`. Do not hardcode this, as resolution requirements vary by experiment.

2.  **Load Observation**:
    *   Use `eh.obsdata.load_uvfits(obs_path)` to load the UVFITS data into an `obs` object.

3.  **Flux Heuristic (The "Zero-Spacing" Approximation)**:
    *   Extract data for the baseline between stations `'APEX'` and `'ALMA'` using `obs.unpack_bl`.
    *   Calculate `flux_const` by taking the median of the amplitude (`'amp'`) of this baseline. This variable represents the total flux (in Janskys) to be distributed across the prior image.

4.  **Unit Conversion**:
    *   The `ehtim` library operates in radians. Convert `args.prior_fwhm` (usually in microarcseconds) and `args.fov` to radians by multiplying by `eh.RADPERUAS`.

5.  **Prior Image Construction**:
    *   Initialize a blank square image object `prior` using `eh.image.make_square(obs, npix, fov)`.
    *   **Primary Gaussian**: Add a Gaussian component to `prior` using `.add_gauss()`.
        *   *Flux*: `flux_const` (calculated in step 3).
        *   *Geometry*: `(prior_fwhm, prior_fwhm, 0, 0, 0)`.
        *   *Note*: Ensure you reassign the result (`prior = prior.add_gauss(...)`) as `ehtim` operations may return new objects rather than modifying in-place.
    *   **Stability Perturbation**: Add a second, tiny Gaussian to `prior`.
        *   *Flux*: `flux_const * 1e-6`.
        *   *Geometry*: Same FWHM, but shifted slightly or centered (e.g., `(prior_fwhm, prior_fwhm, 0, prior_fwhm, prior_fwhm)`).

6.  **Metadata Synchronization**:
    *   Create a simulation image `simim` by copying `prior`.
    *   Explicitly overwrite `simim`'s Right Ascension (`ra`), Declination (`dec`), and Reference Frequency (`rf`) with values from the `obs` object to ensure coordinate alignment during FFT operations.

7.  **Return Payload**:
    *   Pack `obs`, `prior`, `simim`, `flux_const`, `npix`, `fov`, and `gt_path` into a dictionary and return it.

---

## Part C: The Implementation

```python
import numpy as np
import ehtim as eh
from ehtim.observing.obs_helpers import *
import numpy as np


# --- Extracted Dependencies ---

def load_and_preprocess_data(args):
    """Load observation data and preprocess for imaging."""
    obs_path = args.obspath
    gt_path = args.impath
    npix = args.npix

    # Load observation
    obs = eh.obsdata.load_uvfits(obs_path)

    # Define the prior image for MEM regularizer
    # We use the APEX-ALMA baseline as a proxy for zero-spacing flux
    flux_const = np.median(obs.unpack_bl('APEX', 'ALMA', 'amp')['amp'])
    prior_fwhm = args.prior_fwhm * eh.RADPERUAS
    fov = args.fov * eh.RADPERUAS
    zbl = flux_const

    # Initialize empty image structure
    prior = eh.image.make_square(obs, npix, fov).add_gauss(zbl, (prior_fwhm, prior_fwhm, 0, 0, 0))
    
    # Add a tiny Gaussian perturbation for numerical stability
    prior = prior.add_gauss(zbl * 1e-6, (prior_fwhm, prior_fwhm, 0, prior_fwhm, prior_fwhm))

    # Create a simulation image template aligned with observation metadata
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
```