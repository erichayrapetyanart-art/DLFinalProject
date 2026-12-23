"""Split EuroSAT into train / validation / test and give batches to the training loop."""

import os

import torch

import config

# Mean and standard deviation of the ImageNet images (red, green, blue).
# The pretrained network was trained on images normalized with these numbers.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_dataset():
    """Return all images, all labels and the class names."""
    path = os.path.join(config.DATA_FOLDER, "eurosat.pt")
    if not os.path.exists(path):
        raise FileNotFoundError("Data not found. Run first: python download_data.py")
    data = torch.load(path)
    return data["images"], data["labels"], data["class_names"]


def make_split(labels, images_per_class, seed):
    """Choose which images are used for training, validation and testing.

    Returns three tensors of image numbers (indices).
    EuroSAT has no official test split, so we make our own:
      * test and validation are always the same images (SPLIT_SEED);
      * the small training set depends on the seed of the run.
    """
    split_random = torch.Generator().manual_seed(config.SPLIT_SEED)
    run_random = torch.Generator().manual_seed(seed)
    train, val, test = [], [], []

    for class_number in range(config.NUM_CLASSES):
        # Numbers of all images of this class, in a fixed shuffled order.
        indices = torch.where(labels == class_number)[0]
        indices = indices[torch.randperm(len(indices), generator=split_random)]

        test_end = config.TEST_PER_CLASS
        val_end = test_end + config.VAL_PER_CLASS
        test.append(indices[:test_end])
        val.append(indices[test_end:val_end])

        # The rest is the pool from which the labelled training images are drawn.
        pool = indices[val_end:]
        pool = pool[torch.randperm(len(pool), generator=run_random)]
        train.append(pool[:images_per_class])

    return torch.cat(train), torch.cat(val), torch.cat(test)


def prepare_images(images):
    """Turn whole numbers 0..255 into normalized decimal numbers."""
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images.float() / 255 - mean) / std


def random_flip(images):
    """Data augmentation: flip images left-right and up-down, each with probability 1/2.

    A satellite photo has no "up", so a flipped field is still a correct field.
    """
    if torch.rand(1).item() < 0.5:
        images = torch.flip(images, dims=[3])  # left-right
    if torch.rand(1).item() < 0.5:
        images = torch.flip(images, dims=[2])  # up-down
    return images


def training_batches(images, labels, steps):
    """Give `steps` random batches, starting a new shuffled pass when the data ends."""
    order = torch.randperm(len(images))
    position = 0
    batch_size = min(config.BATCH_SIZE, len(images))

    for _ in range(steps):
        if position + batch_size > len(images):
            order = torch.randperm(len(images))
            position = 0
        chosen = order[position:position + batch_size].to(images.device)
        position += batch_size
        yield random_flip(prepare_images(images[chosen])), labels[chosen]
