

# Section 4: Data Preprocessing

Having established the theoretical framework of Deep Probabilistic Imaging (DPI) and the flow-based generative models in the previous section, we now turn to the practical ingestion of interferometric data. Before the neural network can learn a posterior distribution, the raw telescope observations must be standardized, and physical constraints—specifically the total flux and field of view—must be encoded into a prior.

## Part A: The Physicist's View

In radio interferometry, we do not observe the image $x$ directly. Instead, we observe complex visibilities $V_{a,b}$ on baselines between telescope pairs $(a,b)$. The preprocessing stage serves two physical purposes: estimating the total energy (flux) of the source and defining the geometric support for the reconstruction.

**1. Flux Estimation via Zero-Spacing:**
The total integrated flux density of the source, denoted as $I_{total}$, corresponds to the visibility amplitude at a spatial frequency of zero ($u=v=0$). While long baselines resolve fine details, short baselines measure large-scale structure. We approximate the zero-spacing flux ($V_0$) using the shortest available baseline in the array (typically APEX to ALMA for EHT data):
$$ I_{total} \approx |V_{\text{APEX-ALMA}}| $$
This value, `zbl` (Zero Baseline), constrains the total energy budget of our reconstructed image.

**2. The Prior Distribution:**
DPI requires a base distribution or a regularization target. We construct a Gaussian prior centered in the field of view (FOV). If the image domain is $\Omega$, our prior image $x_{prior}$ is defined as:
$$ x_{prior}(l,m) = \mathcal{N}((l,m) | \mu=0, \sigma=\text{FWHM}) $$
where $(l,m)$ are spatial coordinates. To break potential symmetries during the initial optimization steps, we often superimpose a second, negligible Gaussian offset from the center. This acts as a "soft" initialization, guiding the network toward the center of the FOV without imposing hard structural constraints.

## Part B: The Engineer's View

The implementation relies on the `ehtim` (EHT Imaging) library to handle the UVFITS file format. To ensure the code matches the reference implementation exactly, we must be specific about argument mapping (specifically `args.impath`) and the exact signature of the Gaussian generation methods.

**1. Setup and Imports:**
*   Define the function `load_and_preprocess_data(args)`.
*   **Crucial Import:** Ensure `from ehtim.observing.obs_helpers import *` is included, as `ehtim` often relies on these helpers being present in the namespace.

**2. Path and Variable Extraction:**
*   Extract `obs_path` from `args.obspath`.
*   **Correction from previous iteration:** Extract `gt_path` (Ground Truth path) from `args.impath`. Do not look for `args.gt_path`; the reference implementation expects the argument to be named `impath`.
*   Extract `npix` from `args.npix`.

**3. Observation Loading:**
*   Load the observation file using `eh.obsdata.load_uvfits(obs_path)`. Assign this to `obs`.

**4. Flux Estimation (The 'APEX-ALMA' Baseline):**
We need to estimate the total flux (`zbl`).
*   **Logic:** Use the baseline between 'APEX' and 'ALMA'.
*   **Implementation:** Use `obs.unpack_bl('APEX', 'ALMA', 'amp')`. This returns a structured array.
*   Access the `['amp']` column and calculate `np.median` to get `flux_const`.
*   Create an alias `zbl = flux_const`.

**5. Geometry and Units:**
*   Convert `args.fov` to radians: `fov = args.fov * eh.RADPERUAS`.
*   Convert `args.prior_fwhm` to radians: `prior_fwhm = args.prior_fwhm * eh.RADPERUAS`.

**6. Prior Construction (Specific `ehtim` Syntax):**
*   **Initialization:** `prior = eh.image.make_square(obs, npix, fov)`. Passing `obs` ensures metadata inheritance.
*   **Main Gaussian:** Use `.add_gauss()`.
    *   Flux: `zbl`.
    *   Geometry Tuple: `(prior_fwhm, prior_fwhm, 0, 0, 0)`.
*   **Symmetry Breaking Artifact:** Chain a second `.add_gauss()` call.
    *   Flux: `zbl * 1e-6`.
    *   Geometry Tuple: `(prior_fwhm, prior_fwhm, 0, prior_fwhm, prior_fwhm)`. (Note the offset in the last two elements).

**7. Metadata Alignment:**
*   Create `simim = prior.copy()`.
*   Explicitly overwrite `simim.ra`, `simim.dec`, and `simim.rf` with the values from `obs.ra`, `obs.dec`, and `obs.rf`.

**8. Data Packaging:**
Return a dictionary named `data` with the following keys. Ensure `gt_path` maps to the variable extracted in Step 2.
*   `'obs'`, `'prior'`, `'simim'`, `'flux_const'`, `'npix'`, `'fov'`, `'gt_path'`.

## Part C: The Implementation

```python
import numpy as np
import ehtim as eh
from ehtim.observing.obs_helpers import *

def load_and_preprocess_data(args):
    """Load observation data and preprocess for imaging."""
    obs_path = args.obspath
    # Map the input argument 'impath' to the internal variable 'gt_path'
    gt_path = args.impath
    npix = args.npix

    # Load observation
    obs = eh.obsdata.load_uvfits(obs_path)

    # Define the prior image for MEM regularizer
    # We use the APEX-ALMA baseline to estimate the zero-baseline flux
    flux_const = np.median(obs.unpack_bl('APEX', 'ALMA', 'amp')['amp'])
    
    # Convert units from microarcseconds to radians
    prior_fwhm = args.prior_fwhm * eh.RADPERUAS
    fov = args.fov * eh.RADPERUAS
    zbl = flux_const

    # Construct the prior image
    # 1. Initialize square image with observation metadata
    prior = eh.image.make_square(obs, npix, fov)
    # 2. Add main Gaussian source
    prior = prior.add_gauss(zbl, (prior_fwhm, prior_fwhm, 0, 0, 0))
    # 3. Add negligible off-center Gaussian to break symmetry
    prior = prior.add_gauss(zbl * 1e-6, (prior_fwhm, prior_fwhm, 0, prior_fwhm, prior_fwhm))

    # Create simulation image copy and ensure metadata alignment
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