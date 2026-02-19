# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

import torch
import torch.nn as nn
import torch.nn.functional as F

from libs.contrastive_model import *
from libs.moco_model import *
from libs.model import *


class MultiTaskUncertaintyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # Learnable uncertainty weights for 4 tasks
        self.task_log_vars = nn.Parameter(torch.zeros(4))

    def forward(
        self,
        env_logits,
        obj_logits,
        type_logits,
        fused_logits,
        env_labels,
        obj_labels,
        type_labels,
        fused_labels,
    ):
        # Compute raw losses
        loss_env = F.cross_entropy(env_logits, env_labels)
        loss_obj = F.cross_entropy(obj_logits, obj_labels)
        loss_type = F.cross_entropy(type_logits, type_labels)
        loss_fused = torch.tensor(0.0, device=env_logits.device)
        
        if fused_logits is not None and fused_labels is not None:
            loss_fused = F.cross_entropy(fused_logits, fused_labels)

        # Apply uncertainty weighting
        precision_env = 0.5 * torch.exp(-self.task_log_vars[0])
        weighted_env = precision_env * loss_env + 0.5 * self.task_log_vars[0]

        precision_obj = 0.5 * torch.exp(-self.task_log_vars[1])
        weighted_obj = precision_obj * loss_obj + 0.5 * self.task_log_vars[1]

        precision_type = 0.5 * torch.exp(-self.task_log_vars[2])
        weighted_type = precision_type * loss_type + 0.5 * self.task_log_vars[2]

        precision_fused = 0.5 * torch.exp(-self.task_log_vars[3])
        weighted_fused = precision_fused * loss_fused + 0.5 * self.task_log_vars[3]

        total_loss = weighted_env + weighted_obj + weighted_type + weighted_fused

        loss_dict = {
            "total": total_loss.item(),
            "env": loss_env.item(),
            "obj": loss_obj.item(),
            "type": loss_type.item(),
            "fused": loss_fused.item(),
            "w_env": precision_env.item(),
            "w_obj": precision_obj.item(),
            "w_type": precision_type.item(),
            "w_fused": precision_fused.item(),
        }

        return total_loss, loss_dict


class MultiTaskWithFusionModel(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        num_env_classes: int = 5,
        num_obj_classes: int = 5,
        num_type_classes: int = 2,
        num_fused_classes: int = 100,
        shared_hidden_dim: int = 512,
        task_hidden_dim: int = 256,
        dropout: float = 0.3,
        use_preprocessing = False,
        use_attention_fusion: bool = True,
    ):
        super(MultiTaskWithFusionModel, self).__init__()

        self.use_attention_fusion = use_attention_fusion
        if pretrained:
            # Select the base model to start with.
            # self.base_model = load_moco_model("./Models/moco_mixdata_best_model.pth")
            self.base_model = load_contrastive_model("./Models/mobilenet_v2_simclr_pretrain.pth")
        else:
            self.base_model = Model()

        self.backbone, backbone_output_dim = self.base_model.get_backbone()

        # Shared head for feature linearization
        self.shared_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(backbone_output_dim, shared_hidden_dim),
            nn.BatchNorm1d(shared_hidden_dim),
            nn.ReLU(),
        )

        # ============================== HEADS ==============================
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
            nn.Linear(shared_hidden_dim, task_hidden_dim ), # // 2 Deprecated
            nn.ReLU(), 
            nn.Dropout(dropout),
            nn.BatchNorm1d(task_hidden_dim ), # // 2 
        )


        self.env_classifier = nn.Linear(task_hidden_dim, num_env_classes)
        self.obj_classifier = nn.Linear(task_hidden_dim, num_obj_classes)
        self.type_classifier = nn.Linear(task_hidden_dim, num_type_classes) # // 2 

        if self.use_attention_fusion: 
            # Create the attention model thath take the feature from heads
            self.fusion_attention = TaskAttentionFusion(
                env_dim=task_hidden_dim,
                obj_dim=task_hidden_dim,
                type_dim=task_hidden_dim,  # // 2 
                hidden_dim=task_hidden_dim,
                num_heads=8,
            )

            self.fusion_classifier = nn.Sequential(
                # Shared hidden dim because there is the skip connection from shrd layr
                nn.Linear(shared_hidden_dim + task_hidden_dim, task_hidden_dim), # 
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(task_hidden_dim),
                nn.Linear(task_hidden_dim, num_fused_classes),
            )
        else:
            self.fusion_classifier = nn.Sequential(
                # Simple classification Head for 3+1 model
                nn.Linear(shared_hidden_dim, task_hidden_dim), 
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(task_hidden_dim),
                nn.Linear(task_hidden_dim, num_fused_classes),
            )


    def get_training_transforms(self):
        # return the same transforms
        return self.base_model.get_training_transforms()

    def get_validation_transforms(self):
        return self.base_model.get_validation_transforms()

    def forward(self, x, return_attention_weights=False):

        features = self.backbone(x)
        shared_repr = self.shared_fc(features) 

        env_feat = self.env_features(shared_repr)
        obj_feat = self.obj_features(shared_repr)
        type_feat = self.type_features(shared_repr)

        env_logits = self.env_classifier(env_feat)
        obj_logits = self.obj_classifier(obj_feat)
        type_logits = self.type_classifier(type_feat)

        fused_logits = None
        attention_weights = None

        if self.use_attention_fusion:
            # Attention skipped
            fused_repr, attention_weights = self.fusion_attention(  
                  env_feat, obj_feat, type_feat
            )
            # not used for shape mismatch: fused_repr + shared_repr (worse results)
            fused_combined = torch.cat([fused_repr, shared_repr], dim=1) # <---
            fused_logits = self.fusion_classifier(fused_combined) # <---
        
        else:
            fused_logits = self.fusion_classifier(shared_repr)


        if return_attention_weights:
            return (
                env_logits,
                obj_logits,
                type_logits,
                fused_logits,
                attention_weights,
            )

        return env_logits, obj_logits, type_logits, fused_logits


class TaskAttentionFusion(nn.Module):
    """
    Attention mechanism to fuse task-specific representations with CLS token
    """
    def __init__(
        self,
        env_dim: int,
        obj_dim: int,
        type_dim: int,
        # feature_dim: int,
        hidden_dim: int,
        num_heads: int = 16,
        num_layers: int = 1,  # Number of transformer layers
    ):
        super(TaskAttentionFusion, self).__init__()

        self.hidden_dim = hidden_dim

        # Project all task features to same dimension
        self.env_proj = nn.Linear(env_dim, hidden_dim)
        self.obj_proj = nn.Linear(obj_dim, hidden_dim)
        self.type_proj = nn.Linear(type_dim, hidden_dim)

        # self.feature_dim = nn.Linear(env_dim, hidden_dim)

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
            norm_first=True,  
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


