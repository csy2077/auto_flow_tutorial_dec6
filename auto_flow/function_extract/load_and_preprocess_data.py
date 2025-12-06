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
