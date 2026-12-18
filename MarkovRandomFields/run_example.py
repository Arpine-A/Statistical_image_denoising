from pathlib import Path
import sys
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from MarkovRandomFields.denoising import fit_models, denoise
from src.dataset import discover_pairs, load_image, split_pairs

root = Path.home() / ".cache/kagglehub/datasets/goutham1208/multi-noises-for-image-denoising/versions/1"

all_pairs = discover_pairs(root)
calibration, test = split_pairs(all_pairs)
params = fit_models({"gaussian": calibration["gaussian"]}, calibration=270, size=96)

original_path, noisy_path = test["gaussian"][0]
original = load_image(original_path, 80)
noisy = load_image(noisy_path, 80)

denoised, converged, iterations, message = denoise(
    noisy, "gaussian", params["gaussian"],
    likelihood_type="matched",
    prior="absolute",
    strength=1.0,
    maxiter=2000,
)

print(f"Converged: {converged}, iterations: {iterations}")
print(message)

fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
for ax, img, title in zip(
    axes, [original, noisy, denoised], ["Original", "Noisy", "MRF MAP"]
):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")

plt.savefig("denoised.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
plt.show()
