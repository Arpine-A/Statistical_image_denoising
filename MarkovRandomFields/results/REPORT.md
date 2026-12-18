# MRF denoising results

## Dataset

The downloaded dataset contains 300 original JPGs (512×512) and 300 same-named observations in each of seven folders: `gaussian`, `salt_and_pepper`, `speckle`, `quantization`, `multiplicative`, `poisson`, and `jpeg`. All 300 names match across all folders, and every decoded image has the same dimensions. The experiment converts images to grayscale, normalizes to `[0,1]`, and uses matching central 96×96 crops so stored pixel observations are preserved.

## Experiment

Noise parameters were estimated on the first 30 filename-sorted pairs. The other 270 pairs form the evaluation pool; this run used a seeded sample of 20 images for each noise type. It compares the observed baseline with MAP estimates using quadratic and absolute-value pairwise MRF priors at λ = 0.1, 1, 10, and 100. Non-Gaussian likelihoods are compared with an iid Gaussian diagnostic. The run completed 2,080 MAP optimizations with no optimizer iteration failures.

The table reports the observed baseline and the grid setting with the highest mean PSNR for the matched likelihood. Each cell gives mean MSE / PSNR (dB) / SSIM across the 20 evaluation images. The same images select the grid setting and report its score, so treat the selected result as exploratory rather than an unbiased estimate of future performance.

| Noise | Observed | Highest-PSNR matched MAP (prior, λ) |
| --- | --- | --- |
| Gaussian | 0.00421 / 23.76 / 0.562 | 0.00135 / 29.60 / 0.837 (absolute, 1.0) |
| Salt and pepper | 0.01500 / 18.27 / 0.447 | 0.00744 / 24.52 / 0.711 (quadratic, 10) |
| Speckle | 0.00115 / 30.19 / 0.820 | 0.00056 / 33.23 / 0.923 (absolute, 1.0) |
| Quantization | 0.00432 / 23.66 / 0.829 | 0.00164 / 28.24 / 0.826 (quadratic, 0.1) |
| Multiplicative | 0.02095 / 17.47 / 0.365 | 0.00493 / 24.16 / 0.665 (quadratic, 1.0) |
| Poisson | 0.00081 / 31.18 / 0.841 | 0.00042 / 34.04 / 0.925 (absolute, 1.0) |
| JPEG | 0.00095 / 32.03 / 0.906 | 0.00086 / 32.54 / 0.913 (absolute, 1.0) |

## Interpretation

- The largest PSNR gains were for multiplicative (+6.69 dB), salt-and-pepper (+6.25 dB), and Gaussian (+5.84 dB). Quantization gained 4.58 dB but slightly lowered SSIM.
- λ = 1 was best for most noise types; salt-and-pepper benefited from λ = 10, while quantization favored λ = 0.1. λ = 100 substantially oversmoothed most images. At λ = 1, the absolute prior often gave higher SSIM, but the quadratic prior had higher average scores across the expanded grid because the absolute prior degraded more at strong regularization. The better prior depends on noise type and λ.
- The assumed likelihood changed results. The interval-censored quantization model improved PSNR over the iid Gaussian diagnostic by about 4.5 dB at each model's best grid setting, while its SSIM was lower. For salt-and-pepper, the Gaussian diagnostic still scored 1.34 dB higher than the fitted impulse mixture. The diagnostic exposes sensitivity to the likelihood and calibration/model mismatch; it does not establish that Gaussian noise is the true corruption law.

Noise likelihoods are approximations documented in the project [README](../README.md). In particular, JPEG errors are block-correlated while the experiment uses an iid Gaussian approximation. Calibration uses paired references, and the default analysis uses small center crops; conclusions should be rechecked over more images and at larger crops before being treated as general findings.
