import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


class Model(nn.Module):
    def __init__(self, num_classes=100, pretrained=False):
        """
        Args:
            num_classes (int): Number of output classes.
            pretrained (bool): Whether to load ImageNet weights.
        """
        super(Model, self).__init__()
        # Load backbone
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.network = mobilenet_v3_small(weights=weights)
        # MobileNetV3 Small classifier is a Sequential block:
        # [0] Linear, [1] Hardswish, [2] Dropout, [3] Linear
        # We replace index [3] to match our custom class count
        in_features = self.network.classifier[-1].in_features
        self.network.classifier[-1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        """
        Standard forward pass.
        Input shape: (Batch, 3, H, W)
        """
        return self.network(x)

    def get_preprocessing(self):
        """
        Returns the specific transforms (resize, crop, normalize)
        required for this model's pretrained weights.
        """
        return MobileNet_V3_Small_Weights.DEFAULT.transforms()

    def freeze_backbone(self, freeze=True):
        """
        Freezes all layers except the final classifier for fine-tuning.
        """
        for param in self.network.features.parameters():
            param.requires_grad = not freeze
