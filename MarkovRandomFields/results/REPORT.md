# MRF denoising results

## Dataset and evaluation

Noise parameters were estimated from the 270 calibration image pairs. The fixed seed-42 split reserves 30 held-out pairs for evaluation; each cell below averages the 30 images. Images use grayscale, normalized 96×96 center crops. The experiment compares the observed baseline with MAP estimates using quadratic and absolute-value pairwise MRF priors at λ = 0.1, 1, 10, and 100. Non-Gaussian likelihoods are also compared with an iid Gaussian diagnostic.

The table reports the observed baseline and the matched-likelihood grid setting with the highest mean PSNR. Because that setting is selected using scores from these same 30 held-out images, the selected MAP scores are exploratory and are not an unbiased final estimate. Use calibration data to select prior and λ before treating test scores as final.

| Noise | Observed MSE / PSNR / SSIM | Highest-PSNR matched MAP (prior, λ) |
| --- | --- | --- |
| Gaussian | 0.00412 / 23.87 / 0.507 | 0.00124 / 30.28 / 0.865 (absolute, 1.0) |
| Salt-and-pepper | 0.01586 / 18.05 / 0.412 | 0.00802 / 25.18 / 0.728 (quadratic, 10.0) |
| Speckle | 0.00122 / 30.27 / 0.757 | 0.00052 / 33.84 / 0.935 (absolute, 1.0) |
| Quantization | 0.00451 / 23.71 / 0.862 | 0.00233 / 27.18 / 0.858 (quadratic, 1.0) |
| Multiplicative | 0.02268 / 17.51 / 0.342 | 0.00657 / 23.75 / 0.674 (quadratic, 1.0) |
| Poisson | 0.00082 / 31.25 / 0.785 | 0.00037 / 34.71 / 0.921 (absolute, 1.0) |
| JPEG | 0.00080 / 33.47 / 0.921 | 0.00070 / 34.12 / 0.930 (absolute, 1.0) |

The top matched-likelihood PSNR gains were for multiplicative (+6.24 dB), salt-and-pepper (+7.13 dB), and Gaussian (+6.41 dB). These grid-selected comparisons share the evaluation sample used for selection. Noise likelihoods are approximations documented in the project [README](../../README.md); JPEG errors are block-correlated while the experiment uses an iid Gaussian approximation.
