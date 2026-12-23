"""Download EuroSAT (RGB version, 27,000 images) and pack it into one fast file.

Run once:  python download_data.py
"""

import hashlib
import os
import urllib.request
import zipfile

import numpy as np
import torch
from PIL import Image

import config

ZIP_PATH = os.path.join(config.DATA_FOLDER, "EuroSAT_RGB.zip")
TENSOR_PATH = os.path.join(config.DATA_FOLDER, "eurosat.pt")


def download_zip():
    """Download the official zip file and check that it is not damaged."""
    if not os.path.exists(ZIP_PATH):
        print("Downloading EuroSAT (about 95 MB)...")
        urllib.request.urlretrieve(config.DATA_URL, ZIP_PATH)

    with open(ZIP_PATH, "rb") as file:
        md5 = hashlib.md5(file.read()).hexdigest()
    if md5 != config.DATA_MD5:
        raise RuntimeError(f"The file is damaged. Delete {ZIP_PATH} and run again.")


def pack_images():
    """Read all JPEG files and save them as one tensor.

    Opening 27,000 small files again and again is slow. One big tensor
    (only about 330 MB) fits in memory and makes training much faster.
    """
    images, labels = [], []
    with zipfile.ZipFile(ZIP_PATH) as archive:
        # Paths look like  EuroSAT_RGB/Forest/Forest_12.jpg
        paths = sorted(p for p in archive.namelist() if p.endswith(".jpg"))
        class_names = sorted({p.split("/")[-2] for p in paths})

        for path in paths:
            with archive.open(path) as file:
                image = np.array(Image.open(file).convert("RGB"))  # 64 x 64 x 3
            images.append(image)
            labels.append(class_names.index(path.split("/")[-2]))

    images = torch.from_numpy(np.stack(images))  # N x 64 x 64 x 3
    images = images.permute(0, 3, 1, 2)          # PyTorch wants N x 3 x 64 x 64
    labels = torch.tensor(labels)

    torch.save({"images": images, "labels": labels, "class_names": class_names}, TENSOR_PATH)
    print(f"Saved {len(images)} images of {len(class_names)} classes to {TENSOR_PATH}")
    for number, name in enumerate(class_names):
        print(f"  {name}: {(labels == number).sum().item()} images")


if __name__ == "__main__":
    os.makedirs(config.DATA_FOLDER, exist_ok=True)
    if os.path.exists(TENSOR_PATH):
        print("The data is already prepared.")
    else:
        download_zip()
        pack_images()
