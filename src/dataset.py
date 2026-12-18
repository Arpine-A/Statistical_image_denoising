"""Dataset pairing, preprocessing, and reproducible team split."""

from pathlib import Path

import numpy as np
from PIL import Image

NOISE_TYPES = ("gaussian", "salt_and_pepper", "speckle", "quantization",
               "multiplicative", "poisson", "jpeg")
CALIBRATION_COUNT = 270
TEST_COUNT = 30
IMAGE_SIZE = 96
SPLIT_SEED = 42


def load_image(path, size=IMAGE_SIZE):
    """Load a grayscale image scaled to [0,1], using a centered crop."""
    im = Image.open(path).convert("L")
    if size:
        left = max((im.width - size) // 2, 0)
        top = max((im.height - size) // 2, 0)
        im = im.crop((left, top, left + size, top + size))
    return np.asarray(im, dtype=np.float64) / 255.0


def discover_pairs(root):
    """Return clean/noisy paths grouped by noise and matched by filename."""
    base = Path(root) / "dataset"
    originals = {p.name: p for p in (base / "original").glob("*.jpg")}
    pairs = {}
    for noise in NOISE_TYPES:
        folder = base / "noises" / noise
        noisy = {p.name: p for p in folder.glob("*.jpg")}
        if set(noisy) != set(originals):
            raise ValueError(f"Clean/noisy filenames do not match for {noise}")
        pairs[noise] = [(originals[name], noisy[name]) for name in sorted(originals)]
    return pairs


def split_pairs(pairs, calibration_count=CALIBRATION_COUNT,
                test_count=TEST_COUNT, seed=SPLIT_SEED):
    """Return the same seeded, filename-aligned calibration and test images."""
    names = sorted(path.name for path, _ in pairs[NOISE_TYPES[0]])
    if calibration_count + test_count > len(names):
        raise ValueError("Calibration and test counts exceed available images")
    order = np.random.default_rng(seed).permutation(len(names))
    calibration_names = {names[i] for i in order[:calibration_count]}
    test_names = {names[i] for i in order[calibration_count:calibration_count + test_count]}
    calibration, test = {}, {}
    for noise, items in pairs.items():
        by_name = {clean.name: (clean, noisy) for clean, noisy in items}
        calibration[noise] = [by_name[n] for n in names if n in calibration_names]
        test[noise] = [by_name[n] for n in names if n in test_names]
    return calibration, test
