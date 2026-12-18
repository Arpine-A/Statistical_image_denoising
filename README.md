# Statistical Methods of Image Denoising

Three team members compare statistical image-denoising methods using the same paired dataset, split, preprocessing, and evaluation metrics.

## Project structure

```text
src/
  dataset.py       Dataset pairing, image loading, and fixed 270/30 split
  evaluation.py    Shared MSE, PSNR, and SSIM
method1/           MRF/MAP implementation and its results/
method2/           Reserved for the second method
method3/           Reserved for the third method
statistical_methods_image_denoising.tex
```

## Shared data and metrics

The Kaggle dataset contains 300 clean images and matching noisy versions for seven noise types. `src/dataset.py` matches files by name, loads grayscale center crops normalized to `[0,1]`, and returns a reproducible 270-pair calibration split and 30-pair held-out test split using seed 42. All three methods must use this same split.

```python
from src.dataset import discover_pairs, load_image, split_pairs
from src.evaluation import evaluate

pairs = discover_pairs(dataset_root)
calibration_pairs, test_pairs = split_pairs(pairs, seed=42)
scores = evaluate(clean_image, reconstructed_image)
```

`evaluate` returns `MSE`, `PSNR` in dB, and `SSIM`. Inputs must be aligned, same-shaped grayscale arrays normalized to `[0,1]`. Use only the 270-pair calibration set for estimating parameters and choosing method settings. Reserve all 30 test pairs for final evaluation.

## Method 1: MRF/MAP

The MRF implementation uses noise-specific likelihoods, compares quadratic and smoothed absolute-value priors, and minimizes the explicit MAP energy with L-BFGS-B.

From the project root:

```bash
python -m pip install numpy pillow scipy scikit-image matplotlib kagglehub
python -c 'import kagglehub; print(kagglehub.dataset_download("goutham1208/multi-noises-for-image-denoising"))'
python -m MarkovRandomFields.denoising
```

The results are saved in `method1/results/`. Add the other two implementations and their results to `method2/` and `method3/`, importing the shared dataset and evaluation functions from `src/`.
