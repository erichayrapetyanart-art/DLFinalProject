"""THE CORE OF THE PROJECT: the three methods that we compare.

  scratch   random weights,     everything is trained
  frozen    ImageNet weights,   only the new head is trained
  finetune  ImageNet weights,   everything is trained, the backbone with a smaller learning rate

All three use the same architecture: ResNet-18 with a new last layer ("head").
"""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

import config


class TransferModel(nn.Module):
    """A ResNet-18 split into a backbone (feature extractor) and a head (classifier)."""

    def __init__(self, method):
        super().__init__()
        self.method = method

        # Step 1: take the network, with ImageNet weights or with random weights.
        if method == "scratch":
            self.backbone = resnet18(weights=None)
        else:
            self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

        # Step 2: remove the old head (it predicts the 1000 ImageNet classes).
        # nn.Identity does nothing: now the backbone returns 512 features per image.
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # Step 3: add a new head with random weights for our 10 classes.
        self.head = nn.Linear(num_features, config.NUM_CLASSES)

        # Step 4: freezing. No gradient is computed for the backbone weights.
        if method == "frozen":
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def forward(self, images):
        features = self.backbone(images)
        return self.head(features)

    def train(self, mode=True):
        """Switch between training mode and evaluation mode.

        BatchNorm layers keep a running mean and variance, and in training mode
        they update them even when requires_grad is False. A frozen backbone
        must not change at all, so we always keep it in evaluation mode.
        """
        super().train(mode)
        if self.method == "frozen":
            self.backbone.eval()
        return self


def make_optimizer(model, head_lr, backbone_lr):
    """Create the optimizer with two learning rates: one for the head, one for the backbone."""
    groups = [{"params": model.head.parameters(), "lr": head_lr}]
    if model.method != "frozen":
        groups.append({"params": model.backbone.parameters(), "lr": backbone_lr})
    return torch.optim.SGD(groups, momentum=config.MOMENTUM, weight_decay=config.WEIGHT_DECAY)
