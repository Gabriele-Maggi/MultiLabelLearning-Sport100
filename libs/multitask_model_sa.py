import torch
import torch.nn as nn
import torch.nn.functional as F

from libs.contrastive_model import *
from libs.moco_model import *
from libs.model import *


class SegmentationClassificationLoss(nn.Module):
    """Combined loss for segmentation and classification tasks"""
    def __init__(self, num_classes_seg=20, num_classes_clf=100, imbalance_factor=1.0):
        super().__init__()
        self.num_classes_seg = num_classes_seg
        self.num_classes_clf = num_classes_clf
        self.imbalance_factor = imbalance_factor  # ==== only: scale for seg/clf balance
        # Learnable uncertainty weights for 2 main tasks
        self.task_log_vars = nn.Parameter(torch.zeros(2))

    def compute_class_weights(self, seg_labels, num_classes, epsilon=1e-5, normalize=True):
        """
        Compute inverse-frequency class weights for segmentation.
        
        Args:
            seg_labels: (B, H, W) tensor with class indices (0=background)
            num_classes: total number of segmentation classes
            epsilon: small value to avoid division by zero
            normalize: if True, normalize weights to mean=1 for stability
            
        Returns:
            class_weights: (num_classes,) tensor for F.cross_entropy(weight=...)
        """
        counts = torch.bincount(seg_labels.view(-1), minlength=num_classes).float()  
        weights = 1.0 / (counts + epsilon) 
        if normalize:
            weights = weights / weights.mean() 
        return weights  

    def forward(
        self,
        seg_logits,
        clf_logits,
        seg_labels,
        clf_labels,
    ):
        """
        Args:
            seg_logits: (B, num_classes_seg, H, W) - segmentation predictions
            clf_logits: (B, num_classes_clf) - classification predictions
            seg_labels: (B, H, W) - segmentation ground truth (0=background)
            clf_labels: (B,) - classification ground truth
        """
        # Compute raw losses
        # ==== only: Use CrossEntropy with softmax (not sigmoid+Dice) for multi-class segmentation
        # ==== only: Background is class 0, so NO ignore_index (unless you have explicit ignore label)
        class_weights = self.compute_class_weights(seg_labels=seg_labels, num_classes=self.num_classes_seg)  
        
        loss_seg = F.cross_entropy(seg_logits, seg_labels, weight=class_weights)  

        loss_clf = F.cross_entropy(clf_logits, clf_labels)

        # ==== only: Corrected uncertainty weighting (Kendall et al. 2018)
        # Precision = exp(-log_var); loss weighted by precision + regularization term
        prec_seg = torch.exp(-self.task_log_vars[0])
        weighted_seg = 0.5 * prec_seg * loss_seg + self.task_log_vars[0]  # ==== only: fixed formula

        prec_clf = torch.exp(-self.task_log_vars[1])
        weighted_clf = 0.5 * prec_clf * loss_clf + self.task_log_vars[1]  # ==== only: fixed formula

        total_loss = weighted_seg + weighted_clf

        loss_dict = {
            "total": total_loss.item(),
            "segmentation": loss_seg.item(),
            "classification": loss_clf.item(),
            "w_seg": prec_seg.item(),
            "w_clf": prec_clf.item(),
        }

        return total_loss, loss_dict
        
    # ==== only: dice_loss method REMOVED (incorrect for multi-class mutually-exclusive segmentation)


class DecoderBlock(nn.Module):
    """Decoder block for segmentation head"""
    def __init__(self, in_channels, out_channels, skip_channels=0):
        super().__init__()
        # ==== only: Replace ConvTranspose with Upsample+Conv to avoid checkerboard artifacts
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  # ==== only
            nn.Conv2d(in_channels, out_channels, 3, padding=1),  # ==== only
            nn.BatchNorm2d(out_channels),  # ==== only
            nn.ReLU(inplace=True)  # ==== only
        )  # ==== only
        
        # Process concatenated features if skip connection exists
        # ==== only: FIX - after projection, skip always has 'out_channels', so concat = out_channels*2
        conv_in_channels = out_channels * 2 if skip_channels > 0 else out_channels  # ==== only
        
        # ==== only: Add projection for skip channels if they don't match decoder channels
        self.skip_proj = nn.Identity()
        if skip_channels > 0 and skip_channels != out_channels:
            self.skip_proj = nn.Sequential(  # ==== only
                nn.Conv2d(skip_channels, out_channels, 1),  # ==== only
                nn.BatchNorm2d(out_channels),  # ==== only
                nn.ReLU(inplace=True)  # ==== only
            )  # ==== only
        
        self.conv = nn.Sequential(
            nn.Conv2d(conv_in_channels, out_channels, 3, padding=1),  # ==== now expects out_channels*2 if skip
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip=None):
        x = self.upsample(x)
        if skip is not None:
            # ==== only: Project skip to match decoder channels if needed
            skip = self.skip_proj(skip)  # ==== only
            # ==== only: Ensure spatial alignment (in case of rounding differences)
            if x.shape[2:] != skip.shape[2:]:  # ==== only
                skip = F.interpolate(skip, size=x.shape[2:], mode='bilinear', align_corners=False)  # ==== only
            x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class SegmentationHead(nn.Module):
    """Segmentation decoder network"""
    def __init__(self, backbone_channels, num_classes, decoder_channels=[256, 128, 64, 32], skip_channels=None):
        super().__init__()
        
        # skip_channels: list of channels from backbone skip connections (low to high resolution)
        # e.g., [96, 32, 24, 16] for MobileNetV2
        if skip_channels is None:
            skip_channels = [0] * (len(decoder_channels) - 1)
        
        # Initial projection from backbone features
        self.input_proj = nn.Sequential(
            nn.Conv2d(backbone_channels, decoder_channels[0], 1),
            nn.BatchNorm2d(decoder_channels[0]),
            nn.ReLU(inplace=True),
        )
        
        # Decoder blocks with progressive upsampling and skip connections
        self.decoder_blocks = nn.ModuleList()
        for i in range(len(decoder_channels) - 1):
            # Skip connections in reverse order (from deep to shallow)
            skip_ch = skip_channels[i] if i < len(skip_channels) else 0
            self.decoder_blocks.append(
                DecoderBlock(decoder_channels[i], decoder_channels[i + 1], skip_channels=skip_ch)
            )
        
        # Final segmentation head
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(decoder_channels[-1], decoder_channels[-1], 3, padding=1),
            nn.BatchNorm2d(decoder_channels[-1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_channels[-1], num_classes, 1)  # ==== only: outputs raw logits (no sigmoid/softmax)
        )

    def forward(self, features, skip_features=None):
        """
        Args:
            features: (B, C, H, W) - backbone features
            skip_features: list of (B, C_i, H_i, W_i) - skip connection features
        Returns:
            seg_logits: (B, num_classes, H_out, W_out) - segmentation logits (raw, for CrossEntropy)
        """
        x = self.input_proj(features)
        
        # Apply decoder blocks with skip connections
        if skip_features is None:
            skip_features = [None] * len(self.decoder_blocks)
        
        for i, decoder in enumerate(self.decoder_blocks):
            skip = skip_features[i] if i < len(skip_features) else None
            x = decoder(x, skip)
        
        # Final segmentation prediction (raw logits)
        seg_logits = self.segmentation_head(x)
        
        return seg_logits


class ClassificationHead(nn.Module):
    """Classification head with multi-task support"""
    def __init__(
        self,
        input_dim,
        num_classes,
        hidden_dim=256,
        dropout=0.3,
    ):
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        """
        Args:
            x: (B, C) - global features
        Returns:
            clf_logits: (B, num_classes)
        """
        return self.classifier(x)


class MultiTask_Seg_Class(nn.Module):
    """
    Multi-task model with both segmentation and classification heads
    """
    def __init__(
        self,
        pretrained: bool = True,
        num_seg_classes: int = 21,  
        num_clf_classes: int = 10,  
        shared_hidden_dim: int = 512,
        classification_hidden_dim: int = 256,
        decoder_channels: list = [512, 256, 128, 64, 32],
        dropout: float = 0.3,
        seg_loss_scale: float = 1.0,  # ==== only: imbalance scaling factor
    ):
        super().__init__()

        # Load backbone
        if pretrained:
            self.base_model = load_moco_model("./Models/moco_mixdata_best_model.pth")
            #self.base_model = load_contrastive_model(
            #    "./Models/mobilenet_v2_ssl_pretrain.pth"
            # )
        else:
            self.base_model = Model()

        self.backbone, backbone_output_dim = self.base_model.get_backbone()
        
        # Skip connection channels from your actual model (decoder goes 7x7->14x14->28x28->56x56)
        # Layer 2-14: 96 channels at 14x14
        # Layer 2-7: 32 channels at 28x28  
        # Layer 2-4: 24 channels at 56x56
        # Added 16 for 112x112 resolution
        self.skip_channels = [96, 32, 24, 16]

        # Shared feature processing for classification
        self.shared_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(backbone_output_dim, shared_hidden_dim),
            nn.BatchNorm1d(shared_hidden_dim),
            nn.ReLU(),
        )

        # Segmentation head (works on spatial features) with skip connections
        self.segmentation_head = SegmentationHead(
            backbone_channels=backbone_output_dim,
            num_classes=num_seg_classes,
            decoder_channels=decoder_channels,
            skip_channels=self.skip_channels,
        )

        # Classification head (works on global features)
        self.classification_head = ClassificationHead(
            input_dim=shared_hidden_dim,
            num_classes=num_clf_classes,
            hidden_dim=classification_hidden_dim,
            dropout=dropout,
        )
        
        # ==== only: Loss imbalance scaling parameter
        self.seg_loss_scale = seg_loss_scale  # ==== only
        
        # Hook to extract intermediate features
        self.skip_features = []
        self._register_hooks()

    def _register_hooks(self):
        """Register forward hooks to extract skip connection features from MobileNetV2"""
        # Based on your model structure:
        # Index 1: layer 2-2 (16 channels, 112x112) 
        # Index 3: layer 2-4 (24 channels, 56x56)
        # Index 6: layer 2-7 (32 channels, 28x28)
        # Index 13: layer 2-14 (96 channels, 14x14)
        skip_indices = [1, 3, 6, 13]
        
        def make_hook(idx):
            def hook(module, input, output):
                self.skip_features.append(output)
            return hook
        
        for idx in skip_indices:
            if idx < len(self.backbone):
                self.backbone[idx].register_forward_hook(make_hook(idx))

    def get_training_transforms(self):
        return self.base_model.get_training_transforms()

    def get_validation_transforms(self):
        return self.base_model.get_validation_transforms()

    def forward(self, x, return_features=False):
        """
        Args:
            x: (B, 3, H, W) - input images
            return_features: whether to return intermediate features
            
        Returns:
            seg_logits: (B, num_seg_classes, H', W') - segmentation predictions (raw logits)
            clf_logits: (B, num_clf_classes) - classification predictions
            features: (optional) intermediate features dict
        """
        # Clear previous skip features
        self.skip_features = []
        
        # Extract spatial features from backbone (hooks will capture skip features)
        spatial_features = self.backbone(x)  # (B, C, H', W')
        
        # Reverse skip features (from low-res to high-res for decoder)
        skip_feats = list(reversed(self.skip_features))
        
        # Segmentation branch (uses spatial features + skip connections)
        seg_logits_56 = self.segmentation_head(spatial_features, skip_feats)
        seg_logits = F.interpolate(seg_logits_56, size=(224, 224), mode='bilinear', align_corners=False)
        
        # Classification branch (uses global pooled features)
        global_features = self.shared_fc(spatial_features)  # (B, shared_hidden_dim)
        clf_logits = self.classification_head(global_features)
        
        if return_features:
            features = {
                'spatial_features': spatial_features,
                'global_features': global_features,
                'skip_features': skip_feats,
            }
            return seg_logits, clf_logits, features
        
        return seg_logits, clf_logits