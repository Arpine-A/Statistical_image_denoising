"""Common image quality metrics used by all methods."""

import numpy as np
from skimage.metrics import structural_similarity


def evaluate(reference, estimate):
    """Return MSE, PSNR in dB, and SSIM for aligned grayscale [0,1] images."""
    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if reference.shape != estimate.shape:
        raise ValueError("Reference and estimate must have identical dimensions")
    mse = float(np.mean((reference - estimate) ** 2))
    psnr = float(10 * np.log10(1 / max(mse, 1e-15)))
    ssim = float(structural_similarity(reference, estimate, data_range=1.0))
    return {"MSE": mse, "PSNR": psnr, "SSIM": ssim}
