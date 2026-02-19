# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

class MoCoModel(nn.Module):
    """
    MoCo model class.
    """
    def __init__(
        self,
        pretrained=False,
        num_proj_hidden=512,
        out_dim=256,
        queue_size=65536,
        momentum=0.999,
        temperature=0.2,
        distributed_gather=False,  
    ):
        super().__init__()
        self.queue_size = queue_size
        self.momentum = momentum
        self.temperature = temperature
        self.out_dim = out_dim
        self.distributed_gather = distributed_gather  # Deprecated

        # Build encoders
        self.encoder_q = self._build_encoder(pretrained, num_proj_hidden, out_dim)
        self.encoder_k = self._build_encoder(pretrained, num_proj_hidden, out_dim)

        # Initialize key encoder with query encoder weights
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        # Register queue buffers (NOT synchronized by DDP leaved to the training with batch shuffle)
        self.register_buffer("queue", torch.randn(out_dim, queue_size))
        self.queue = F.normalize(self.queue, dim=0)  # Initialize with unit vectors
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_is_full", torch.tensor(False))

    def _build_encoder(self, pretrained, num_proj_hidden, out_dim):
        mobilenet = mobilenet_v2(weights=None)
        backbone = mobilenet.features
        backbone_out_features = 1280

        projector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(backbone_out_features, num_proj_hidden),
            nn.BatchNorm1d(num_proj_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(num_proj_hidden, out_dim),
        )
        return nn.Sequential(backbone, projector)

    @torch.no_grad() # Torch broke if it can't flow the gradient 
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1.0 - self.momentum)

    @torch.no_grad() # Torch broke if it can't flow the gradient 
    def _dequeue_and_enqueue(self, keys):
        """
        Update queue with local keys only 
        (no cross-GPU gather when distributed_gather=False).
        """
        # Optionally gather keys from all GPUs (standard MoCo behavior)
        if self.distributed_gather and dist.is_available() and dist.is_initialized():
            # print("Debuugg:", keys)
            keys = self._all_gather(keys)  # Shape: (global_batch_size, out_dim)

        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr.item())

        # Replace oldest keys in queue
        if ptr + batch_size <= self.queue_size:
            self.queue[:, ptr:ptr + batch_size] = keys.T
            ptr = (ptr + batch_size) % self.queue_size
        else:
            remaining = self.queue_size - ptr
            self.queue[:, ptr:] = keys[:remaining].T
            self.queue[:, :batch_size - remaining] = keys[remaining:].T
            ptr = batch_size - remaining

        # Update full status
        if not self.queue_is_full and ptr == 0:
            self.queue_is_full.copy_(torch.tensor(True))

        self.queue_ptr[0] = ptr

    @torch.no_grad() # Torch broke if it can't flow the gradient 
    def _all_gather(self, tensor):
        """Gather tensors from all GPUs (only used when distributed_gather=True)."""
        world_size = dist.get_world_size()
        if world_size == 1:
            return tensor
        tensors_gather = [torch.ones_like(tensor) for _ in range(world_size)]
        dist.all_gather(tensors_gather, tensor)
        return torch.cat(tensors_gather, dim=0)

    def forward(self, im_q, im_k):
        # Query features
        q = self.encoder_q(im_q)
        q = F.normalize(q, dim=1)

        # Key features (with momentum update)
        with torch.no_grad():
            self._momentum_update_key_encoder()
            k = self.encoder_k(im_k)
            k = F.normalize(k, dim=1)

        # Positive logits
        l_pos = torch.einsum('nc,nc->n', q, k).unsqueeze(-1) 
        # row-wise dot product, nc,nc->n tell pythorc
        # two dimensions: a batch or sequence dimension (n) and a channel or feature dimension (c)
        # q, k (nc, nc)

        # Negative logits from local queue
        if self.queue_is_full:
            l_neg = torch.einsum('nc,ck->nk', q, self.queue.clone().detach())
        else:
            valid_size = int(self.queue_ptr.item())
            if valid_size > 0:
                l_neg = torch.einsum('nc,ck->nk', q, self.queue[:, :valid_size].clone().detach())
            else:
                l_neg = torch.zeros(q.size(0), 0, device=q.device)

        # Combine and scale
        logits = torch.cat([l_pos, l_neg], dim=1) / self.temperature
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)

        # Update queue with current keys
        self._dequeue_and_enqueue(k)

        return logits, labels
        
    # == Same functions as simclr ==
    def get_backbone(self): # <- as simclr
        return self.encoder_q[0], 1280 

    def get_features(self, x):
        """
        Get backbone features without projection (useful for downstream tasks).
        Args:
            x: Input tensor (Batch, 3, 224, 224)
        Returns:
            h: Feature embeddings from backbone (Batch, 1280)
        """
        # Extract only the backbone (first module in encoder_q)
        backbone = self.encoder_q[0]
        h = backbone(x)
        h = F.adaptive_avg_pool2d(h, 1)
        h = torch.flatten(h, 1)
        return h

    def get_projector_features(self, x):
        """
        Get projector features  for downstream tasks.
        Args:
            x: Input tensor (Batch, 3, 224, 224)
        Returns:
            z: Projected embeddings (Batch, out_dim)
        """
        z = self.encoder_q(x)
        return z

    def freeze_backbone(self, freeze=True):
        """
        Freeze/unfreeze the backbone for fine-tuning.
        """
        backbone = self.encoder_q[0]
        for param in backbone.parameters():
            param.requires_grad = not freeze

    def freeze_projector(self, freeze=True):
        """
        Freeze/unfreeze the projector for fine-tuning.
        """
        projector = self.encoder_q[1]
        for param in projector.parameters():
            param.requires_grad = not freeze

    def get_contrastive_transforms(self):
        """
        Returns augmentation transforms for contrastive learning.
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
    def __init__(self, feature_dim=256, num_classes=100):
        super(LinearClassifier, self).__init__()
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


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


def create_moco_model(
    pretrained=False, projection_dim=128, queue_size=65536, momentum=0.999
):
    """
    Create a MoCo model.
    Args:
        projection_dim: Dimension of projection head output
        queue_size: Size of the negative sample queue
        momentum: Momentum coefficient for key encoder update
    Returns:
        MoCoModel
    """
    return MoCoModel(
        pretrained=pretrained,
        num_proj_hidden=512,
        out_dim=projection_dim,
        queue_size=queue_size,
        momentum=momentum,
    )


def create_downstream_moco_model(
    moco_model,
    num_classes=100,
    freeze_backbone=False,
    freeze_projector=False,
    use_projector_features=True,
):
    """
    Create a model for downstream classification from pretrained MoCo model.
    Args:
        moco_model: Trained MoCoModel
        num_classes: Number of classes for downstream task
        freeze_backbone: Whether to freeze the backbone
        freeze_projector: Whether to freeze the projector
        use_projector_features: If True, use projector output; if False, use backbone features
    Returns:
        DownstreamModel with backbone + classifier
    """
    # Freeze backbone if requested
    if freeze_backbone:
        moco_model.freeze_backbone(True)

    # Freeze projector if requested
    if freeze_projector:
        moco_model.freeze_projector(True)

    # Determine feature dimension
    if use_projector_features:
        # Get the output dimension of the projector
        feature_dim = moco_model.encoder_q[1][-1].out_features
    else:
        feature_dim = 1280  # Backbone features

    # Create classifier
    classifier = LinearClassifier(feature_dim=feature_dim, num_classes=num_classes)

    return DownstreamModel(moco_model, classifier, use_projector_features)


def load_moco_model(checkpoint_path, device="cpu", pretrained_backbone=False):
    """
    Loads a saved MoCoModel from a checkpoint.
    Args:
        checkpoint_path (str): Path to the .pth or .pt file.
        device (str): 'cuda' or 'cpu'.
        pretrained_backbone (bool): Whether the architecture should initialize
                                    with ImageNet weights before loading checkpoint.
    Returns:
        model (MoCoModel): The model with loaded weights in eval mode.
    """
    # print("load")
    model = MoCoModel(pretrained=pretrained_backbone)
    state_dict = torch.load(checkpoint_path, map_location=torch.device(device))
    model.load_state_dict(state_dict)
    model.eval()
    return model
