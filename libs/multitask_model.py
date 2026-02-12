from sys import base_exec_prefix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from libs.contrastive_model import *
from libs.model import *


class MultiTaskModel(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        num_env_classes: int = 5,
        num_obj_classes: int = 5,
        num_type_classes: int = 2,
        shared_hidden_dim: int = 512,
        task_hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super(MultiTaskModel, self).__init__()

        self.base_model = Model()
        self.backbone, backbone_output_dim = self.base_model.get_backbone()
        # print(self.backbone)
        # print("Model output dim:", backbone_output_dim)
        # Shared representation layer
        self.shared_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(backbone_output_dim, shared_hidden_dim),
            nn.BatchNorm1d(shared_hidden_dim),
        )

        # Task-specific heads
        # Environment head
        self.env_head = nn.Sequential(
            nn.Linear(shared_hidden_dim, task_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(task_hidden_dim),
            nn.Linear(task_hidden_dim, num_env_classes),
        )

        # Object head
        self.obj_head = nn.Sequential(
            nn.Linear(shared_hidden_dim, task_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(task_hidden_dim),
            nn.Linear(task_hidden_dim, num_obj_classes),
        )

        # Type head (simpler since it's binary)
        self.type_head = nn.Sequential(
            nn.Linear(shared_hidden_dim, task_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(task_hidden_dim // 2),
            nn.Linear(task_hidden_dim // 2, num_type_classes),
        )

    def get_training_trasforms(self):
        return self.base_model.get_training_transforms()

    def get_validation_trasforms(self):
        return self.base_model.get_validation_transforms()

    def forward(self, x):
        # Shared feature extraction
        features = self.backbone(x)
        shared_repr = self.shared_fc(features)  # First shared feature layer

        # Task-specific predictions
        env_logits = self.env_head(shared_repr)
        obj_logits = self.obj_head(shared_repr)
        type_logits = self.type_head(shared_repr)

        return env_logits, obj_logits, type_logits

    def compute_loss(
        self,
        env_logits: torch.Tensor,
        obj_logits: torch.Tensor,
        type_logits: torch.Tensor,
        env_labels: torch.Tensor,
        obj_labels: torch.Tensor,
        type_labels: torch.Tensor,
    ):
        """
        Compute multitask loss with optional uncertainty weighting
        """
        # Individual task losses
        loss_env = F.cross_entropy(env_logits, env_labels)
        loss_obj = F.cross_entropy(obj_logits, obj_labels)
        loss_type = F.cross_entropy(type_logits, type_labels)

        # Simple weighted sum (you can adjust weights)
        total_loss = loss_env + loss_obj + loss_type

        loss_dict = {
            "total": total_loss.item(),
            "env": loss_env.item(),
            "obj": loss_obj.item(),
            "type": loss_type.item(),
            "obj": loss_obj.item(),
            "type": loss_type.item(),
        }

        return total_loss, loss_dict
