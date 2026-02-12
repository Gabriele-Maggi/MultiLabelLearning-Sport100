import torch
import torch.nn as nn
import torch.nn.functional as F

from libs.contrastive_model import *
from libs.model import *


class MultiTaskWithFusionModel(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        num_env_classes: int = 5,
        num_obj_classes: int = 5,
        num_type_classes: int = 2,
        num_fused_classes: int = 50,  # Your original fused class count
        shared_hidden_dim: int = 512,
        task_hidden_dim: int = 256,
        dropout: float = 0.3,
        use_attention_fusion: bool = True,
    ):
        super(MultiTaskWithFusionModel, self).__init__()

        self.use_attention_fusion = use_attention_fusion
        if pretrained:
            self.base_model = load_contrastive_model(
                "./Models/mobilenet_v2_ssl_pretrain.pth"
            )
        else:
            self.base_model = Model()

        self.backbone, backbone_output_dim = self.base_model.get_backbone()

        # Shared representation layer
        self.shared_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(backbone_output_dim, shared_hidden_dim),
            nn.BatchNorm1d(shared_hidden_dim),
            nn.ReLU(),
        )

        # Task-specific feature extractors (output intermediate representations)
        self.env_features = nn.Sequential(
            nn.Linear(shared_hidden_dim, task_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(task_hidden_dim),
        )

        self.obj_features = nn.Sequential(
            nn.Linear(shared_hidden_dim, task_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(task_hidden_dim),
        )

        self.type_features = nn.Sequential(
            nn.Linear(shared_hidden_dim, task_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(task_hidden_dim // 2),
        )

        # Task-specific classification heads
        self.env_classifier = nn.Linear(task_hidden_dim, num_env_classes)
        self.obj_classifier = nn.Linear(task_hidden_dim, num_obj_classes)
        self.type_classifier = nn.Linear(task_hidden_dim // 2, num_type_classes)

        if self.use_attention_fusion:
            # Attention-based fusion mechanism
            self.fusion_attention = TaskAttentionFusion(
                env_dim=task_hidden_dim,
                obj_dim=task_hidden_dim,
                type_dim=task_hidden_dim // 2,
                hidden_dim=task_hidden_dim,
                num_heads=8,
            )

            # Fusion classifier
            self.fusion_classifier = nn.Sequential(
                nn.Linear(task_hidden_dim, task_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(task_hidden_dim),
                nn.Linear(task_hidden_dim, num_fused_classes),
            )

    def get_training_transforms(self):
        return self.base_model.get_training_transforms()

    def get_validation_transforms(self):
        return self.base_model.get_validation_transforms()

    def forward(self, x, return_attention_weights=False):
        # Shared feature extraction
        features = self.backbone(x)
        shared_repr = self.shared_fc(features)

        # Task-specific feature extraction
        env_feat = self.env_features(shared_repr)
        obj_feat = self.obj_features(shared_repr)
        type_feat = self.type_features(shared_repr)

        # Task-specific predictions
        env_logits = self.env_classifier(env_feat)
        obj_logits = self.obj_classifier(obj_feat)
        type_logits = self.type_classifier(type_feat)

        # Fusion prediction
        fused_logits = None
        attention_weights = None

        if self.use_attention_fusion:
            fused_repr, attention_weights = self.fusion_attention(
                env_feat, obj_feat, type_feat
            )
            fused_logits = self.fusion_classifier(fused_repr)

        if return_attention_weights:
            return env_logits, obj_logits, type_logits, fused_logits, attention_weights

        return env_logits, obj_logits, type_logits, fused_logits

    def compute_loss(
        self,
        env_logits: torch.Tensor,
        obj_logits: torch.Tensor,
        type_logits: torch.Tensor,
        fused_logits: torch.Tensor,
        env_labels: torch.Tensor,
        obj_labels: torch.Tensor,
        type_labels: torch.Tensor,
        fused_labels: torch.Tensor,
        task_weights=None,
    ):
        """
        Compute multitask loss with fusion

        Args:
            task_weights: Optional dict with keys 'env', 'obj', 'type', 'fused'
        """
        if task_weights is None:
            task_weights = {"env": 1.0, "obj": 1.0, "type": 1.0, "fused": 2.0}

        # Individual task losses
        loss_env = F.cross_entropy(env_logits, env_labels)
        loss_obj = F.cross_entropy(obj_logits, obj_labels)
        loss_type = F.cross_entropy(type_logits, type_labels)

        # Fusion loss
        loss_fused = torch.tensor(0.0, device=env_logits.device)
        if fused_logits is not None and fused_labels is not None:
            loss_fused = F.cross_entropy(fused_logits, fused_labels)

        # Weighted total loss
        total_loss = (
            task_weights["env"] * loss_env
            + task_weights["obj"] * loss_obj
            + task_weights["type"] * loss_type
            + task_weights["fused"] * loss_fused
        )

        loss_dict = {
            "total": total_loss.item(),
            "env": loss_env.item(),
            "obj": loss_obj.item(),
            "type": loss_type.item(),
            "fused": loss_fused.item(),
        }

        return total_loss, loss_dict


class TaskAttentionFusion(nn.Module):
    """
    Attention mechanism to fuse task-specific representations with CLS token
    """

    def __init__(
        self,
        env_dim: int,
        obj_dim: int,
        type_dim: int,
        hidden_dim: int,
        num_heads: int = 4,
        num_layers: int = 2,  # Number of transformer layers
    ):
        super(TaskAttentionFusion, self).__init__()

        self.hidden_dim = hidden_dim

        # Project all task features to same dimension
        self.env_proj = nn.Linear(env_dim, hidden_dim)
        self.obj_proj = nn.Linear(obj_dim, hidden_dim)
        self.type_proj = nn.Linear(type_dim, hidden_dim)

        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))

        # Positional embeddings for tasks (optional but helpful)
        self.task_pos_embed = nn.Parameter(torch.randn(1, 3, hidden_dim))

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN for better training stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Final layer norm
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, env_feat, obj_feat, type_feat):
        """
        Args:
            env_feat: (batch_size, env_dim)
            obj_feat: (batch_size, obj_dim)
            type_feat: (batch_size, type_dim)

        Returns:
            fused_repr: (batch_size, hidden_dim) - from CLS token
            attention_weights: For visualization (optional)
        """
        batch_size = env_feat.size(0)

        # Project to common dimension
        env_proj = self.env_proj(env_feat).unsqueeze(1)  # (batch, 1, hidden_dim)
        obj_proj = self.obj_proj(obj_feat).unsqueeze(1)  # (batch, 1, hidden_dim)
        type_proj = self.type_proj(type_feat).unsqueeze(1)  # (batch, 1, hidden_dim)

        # Stack task representations: (batch, 3, hidden_dim)
        task_sequence = torch.cat([env_proj, obj_proj, type_proj], dim=1)

        # Add positional embeddings to task tokens
        task_sequence = task_sequence + self.task_pos_embed

        # Expand CLS token for batch
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (batch, 1, hidden_dim)

        # Prepend CLS token: (batch, 4, hidden_dim)
        # Sequence: [CLS, env, obj, type]
        sequence = torch.cat([cls_tokens, task_sequence], dim=1)

        # Apply transformer encoder
        encoded = self.transformer(sequence)  # (batch, 4, hidden_dim)

        # Extract CLS token output as fused representation
        fused_repr = self.norm(encoded[:, 0])  # (batch, hidden_dim)

        return fused_repr, encoded
