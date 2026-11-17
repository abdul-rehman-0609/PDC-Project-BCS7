"""Create a few synthetic 2K test images (plus one broken file) so the tool can be
tried before the DIV2K dataset is downloaded. Needs only numpy.

    python scripts/make_sample_images.py --count 8 --out data/samples
"""
import argparse
import os

import numpy as np


def make_image(w, h, seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    r = 128 + 100 * np.sin(x / (40 + 10 * seed))
    g = 255 * y / h
    b = 128 + 100 * np.cos((x + y) / 60)
    img = np.stack([r, g, b], axis=-1)
    for _ in range(12):  # a few solid circles give edges for blur/sharpen to act on
        cx, cy, rad = rng.integers(0, w), rng.integers(0, h), rng.integers(40, 250)
        mask = (x - cx) ** 2 + (y - cy) ** 2 < rad ** 2
        img[mask] = rng.integers(0, 256, 3)
    img += rng.normal(0, 12, img.shape)  # sensor-like noise
    return np.clip(img, 0, 255).astype(np.uint8)


def write_ppm(path, img):
    h, w, _ = img.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(img.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--width", type=int, default=2040)   # DIV2K images are about 2040 x 1356
    ap.add_argument("--height", type=int, default=1356)
    ap.add_argument("--out", default="data/samples")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for i in range(a.count):
        write_ppm(os.path.join(a.out, f"sample_{i:03d}.ppm"), make_image(a.width, a.height, i))
    with open(os.path.join(a.out, "zz_broken.jpg"), "wb") as f:
        f.write(b"this is not an image")  # shows the 'skip unreadable file' path
    print(f"Wrote {a.count} images and 1 broken file to {a.out}")


if __name__ == "__main__":
    main()
