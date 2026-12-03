"""All 50,000 ImageNet validation images, ADM center-cropped to 256 (guided-diffusion
center_crop_arr), in Parquet order -> an ADM-style npz (`arr_0`, uint8 NHWC) and labels `y`.
Usage: python make_real.py <out.npz>   (NRFM_DATA set; any tree with src/)."""
import io
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from src.datasets import root


def center_crop(raw: bytes, size: int = 256) -> np.ndarray:
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    while min(*image.size) >= 2 * size:
        image = image.resize(tuple(x // 2 for x in image.size), resample=Image.BOX)
    scale = size / min(*image.size)
    image = image.resize(tuple(round(x * scale) for x in image.size), resample=Image.BICUBIC)
    arr = np.array(image)
    top, left = (arr.shape[0] - size) // 2, (arr.shape[1] - size) // 2
    return arr[top:top + size, left:left + size]


files = sorted((root() / "imagenet" / "hf" / "data").glob("validation-*.parquet"))
images, labels = [], []
with Pool() as pool:
    for f in files:
        table = pq.read_table(f, columns=["image", "label"])
        images.append(np.stack(pool.map(center_crop, [r["bytes"] for r in table.column("image").to_pylist()], 64)))
        labels.append(table.column("label").to_numpy())
arr_0 = np.concatenate(images)
assert arr_0.shape == (50000, 256, 256, 3), arr_0.shape
np.savez(sys.argv[1], arr_0=arr_0, y=np.concatenate(labels))
print("real", arr_0.shape, "labels per class", np.bincount(np.concatenate(labels)).min(), "-", np.bincount(np.concatenate(labels)).max())
