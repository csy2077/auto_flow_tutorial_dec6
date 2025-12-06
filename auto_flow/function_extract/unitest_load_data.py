import unittest
import os
import numpy as np
import ehtim as eh

# Import the agent's code
from load_1_preprocess import load_and_preprocess_data

class TestDataLoaderReal(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Locate the test file relative to this script
        base_dir = os.path.dirname(__file__)
        cls.uvfits_path = os.path.join(base_dir, 'data', 'obs.uvfits')
        
        # Ensure file exists
        if not os.path.exists(cls.uvfits_path):
            raise FileNotFoundError(f"Test data not found at {cls.uvfits_path}")

    def test_end_to_end_loading(self):
        """
        Runs the agent's function with a REAL file.
        """
        # 1. Setup Arguments (mimicking argparse)
        class Args:
            obspath = self.uvfits_path
            impath = "dummy_gt.fits" # Not used in loading logic, just passed through
            npix = 64
            prior_fwhm = 40.0
            fov = 120.0
            
        args = Args()

        # 2. Run the Agent's Code
        # This will actually trigger ehtim C/Python backend to parse the UVFITS
        result = load_and_preprocess_data(args)

        # 3. Assertions
        
        # A. Check Structure
        self.assertIn('obs', result)
        self.assertIn('simim', result)
        self.assertIsInstance(result['obs'], eh.obsdata.Obsdata)

        # B. Check Physics Logic (Flux Constant)
        # The agent code calculates median amplitude of APEX-ALMA baseline.
        # Since we generated the file, we know there is data there.
        flux_val = result['flux_const']
        self.assertIsInstance(flux_val, float)
        self.assertGreater(flux_val, 0.0)
        
        # C. Check Image Dimensions
        # Agent was asked to create a prior with npix=64
        self.assertEqual(result['prior'].xdim, 64)
        self.assertEqual(result['prior'].ydim, 64)
        
        # D. Check Coordinate Transfer
        # The RA of the prior should match the RA of the observation
        self.assertEqual(result['prior'].ra, result['obs'].ra)

if __name__ == '__main__':
    unittest.main()