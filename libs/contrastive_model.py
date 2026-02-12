import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


class ContrastiveModel(nn.Module):
    """
    Contrastive learning version of MobileNetV2.
    Uses the backbone features + a projection head for contrastive learning.
    """

    def __init__(self, pretrained=False, num_proj_hidden=512, out_dim=256):
        """
        Args:
            pretrained (bool): Whether to load ImageNet pretrained weights
            num_proj_hidden (int): Hidden dimension size in projection head
            out_dim (int): Output dimension of the projection head (embedding size)
        """
        super(ContrastiveModel, self).__init__()

        # Load MobileNetV2 backbone
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        mobilenet = mobilenet_v2(weights=weights)

        # Extract the feature extractor (everything before classifier)
        self.backbone = mobilenet.features

        # MobileNetV2 outputs 1280 features
        backbone_out_features = 1280

        # Projection head for contrastive learning
        # Following SimCLR-style: Linear -> BN -> ReLU -> Linear
        self.projector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # Global average pooling
            nn.Flatten(),
            nn.Linear(backbone_out_features, num_proj_hidden),
            nn.BatchNorm1d(num_proj_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(num_proj_hidden, out_dim),
        )

    def forward(self, x):
        """
        Forward pass through backbone and projection head.

        Args:
            x: Input tensor (Batch, 3, 224, 224)

        Returns:
            z: Projected embeddings (Batch, out_dim) - normalized for contrastive loss
        """
        # Extract features
        h = self.backbone(x)
        # Project to embedding space
        z = self.projector(h)
        # L2 normalize embeddings (important for contrastive learning)
        z = nn.functional.normalize(z, dim=1)
        return z

    def get_features(self, x):
        """
        Get backbone features without projection (useful for downstream tasks).

        Args:
            x: Input tensor (Batch, 3, 224, 224)

        Returns:
            h: Feature embeddings from backbone (Batch, 1280)
        """
        h = self.backbone(x)
        h = nn.functional.adaptive_avg_pool2d(h, 1)
        h = torch.flatten(h, 1)
        return h

    def get_backbone(self):
        return self.backbone, 1280

    def get_projector_features(self, x):
        """
        Get projector features (WITHOUT normalization) for downstream tasks.
        This uses the learned representations from contrastive training.

        Args:
            x: Input tensor (Batch, 3, 224, 224)

        Returns:
            z: Projected embeddings (Batch, out_dim) - NOT normalized
        """
        h = self.backbone(x)
        z = self.projector(h)
        # Don't normalize for downstream tasks
        return z

    def freeze_backbone(self, freeze=True):
        """
        Freeze/unfreeze the backbone for fine-tuning.
        """
        for param in self.backbone.parameters():
            param.requires_grad = not freeze

    def freeze_projector(self, freeze=True):
        """
        Freeze/unfreeze the projector for fine-tuning.
        """
        for param in self.projector.parameters():
            param.requires_grad = not freeze

    def get_contrastive_transforms(self):
        """
        Returns strong augmentation transforms for contrastive learning.
        These should be applied twice to get positive pairs.
        """
        contrastive_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply(
                    [transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8
                ),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.5
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        return contrastive_transform


class LinearClassifier(nn.Module):
    """
    Linear classifier to be trained on top of frozen contrastive features.
    """

    # Changed default to 256 (projector output)
    def __init__(self, feature_dim=256, num_classes=100):
        super(LinearClassifier, self).__init__()
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


# Example usage functions
def create_contrastive_model(pretrained=False, projection_dim=128):
    """
    Create a contrastive learning model.

    Args:
        pretrained: Whether to use ImageNet pretrained weights
        projection_dim: Dimension of projection head output

    Returns:
        ContrastiveMobileNetV2 model
    """
    return ContrastiveModel(
        pretrained=pretrained, num_proj_hidden=512, out_dim=projection_dim
    )


def create_downstream_model(
    contrastive_model,
    num_classes=100,
    freeze_backbone=True,
    freeze_projector=True,
    use_projector_features=True,
):
    """
    Create a model for downstream classification from pretrained contrastive model.

    Args:
        contrastive_model: Trained ContrastiveMobileNetV2
        num_classes: Number of classes for downstream task
        freeze_backbone: Whether to freeze the backbone
        freeze_projector: Whether to freeze the projector
        use_projector_features: If True, use projector output; if False, use backbone features

    Returns:
        Sequential model with backbone + projector + linear classifier
    """
    # Freeze backbone if requested
    if freeze_backbone:
        contrastive_model.freeze_backbone(True)

    # Freeze projector if requested
    if freeze_projector:
        contrastive_model.freeze_projector(True)

    # Determine feature dimension based on what features we're using
    if use_projector_features:
        # Use the output dimension of the projector
        feature_dim = contrastive_model.projector[-1].out_features
    else:
        feature_dim = 1280  # Backbone features

    # Create classifier
    classifier = LinearClassifier(feature_dim=feature_dim, num_classes=num_classes)

    class DownstreamModel(nn.Module):
        def __init__(self, backbone_model, classifier, use_projector):
            super().__init__()
            self.backbone_model = backbone_model
            self.classifier = classifier
            self.use_projector = use_projector

        def forward(self, x):
            # Get features from either projector or backbone
            if self.use_projector:
                features = self.backbone_model.get_projector_features(x)
            else:
                features = self.backbone_model.get_features(x)

            # Classify
            return self.classifier(features)

    return DownstreamModel(contrastive_model, classifier, use_projector_features)


def load_contrastive_model(checkpoint_path, device="cpu", pretrained_backbone=False):
    """
    Loads a saved ContrastiveModel from a checkpoint.

    Args:
        checkpoint_path (str): Path to the .pth or .pt file.
        device (str): 'cuda' or 'cpu'.
        pretrained_backbone (bool): Whether the architecture should initialize
                                    with ImageNet weights before loading checkpoint.

    Returns:
        model (ContrastiveModel): The model with loaded weights in eval mode.
    """

    model = ContrastiveModel(pretrained=pretrained_backbone)
    state_dict = torch.load(checkpoint_path, map_location=torch.device(device))
    model.load_state_dict(state_dict)

    return model
