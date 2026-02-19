# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

import torch
import torch.nn as nn
import torch.nn.functional as F

from libs.contrastive_model import *
from libs.moco_model import *
from libs.model import *


class SegmentationClassificationLoss(nn.Module):
    """Combined loss for segmentation and classification tasks"""
    def __init__(self, num_classes_seg=20, num_classes_clf=100, imbalance_factor=1.0): # imbalance_factor is not used
        super().__init__()

        self.num_classes_seg = num_classes_seg
        self.num_classes_clf = num_classes_clf

        # Learnable uncertainty weights for 2 main tasks
        self.task_log_vars = nn.Parameter(torch.zeros(2))

    def compute_class_weights(self, seg_labels, num_classes, epsilon=1e-5, normalize=True):
        """
        Compute inverse-frequency class weights for segmentation.
        To normalize the difference between big classes: 
        Person with small (pixelwise) classes like balls  
        Args:
            seg_labels: (B, H, W) tensor with class indices (0=background)
            num_classes: total number of segmentation classes
            epsilon: small value to avoid division by zero
            normalize: if True, normalize weights to mean=1 for stability
        Returns:
            class_weights: (num_classes,) tensor for F.cross_entropy(weight=...)
        """
        counts = torch.bincount(seg_labels.view(-1), minlength=num_classes).float()  
        weights = 1.0 / (counts + epsilon) # Inverse proportional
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
        class_weights = self.compute_class_weights(seg_labels=seg_labels, num_classes=self.num_classes_seg)  
        
        loss_seg = F.cross_entropy(seg_logits, seg_labels, weight=class_weights)  # <- Weights for the classes
        loss_clf = F.cross_entropy(clf_logits, clf_labels)

        # Uncertainty weighting (Kendall et al. 2018)
        prec_seg = torch.exp(-self.task_log_vars[0])
        weighted_seg = 0.5 * prec_seg * loss_seg + self.task_log_vars[0]  

        prec_clf = torch.exp(-self.task_log_vars[1])
        weighted_clf = 0.5 * prec_clf * loss_clf + self.task_log_vars[1] 

        total_loss = weighted_seg + weighted_clf

        loss_dict = {
            "total": total_loss.item(),
            "segmentation": loss_seg.item(),
            "classification": loss_clf.item(),
            "w_seg": prec_seg.item(),
            "w_clf": prec_clf.item(),
        }

        return total_loss, loss_dict
        

class DecoderBlock(nn.Module):
    """Decoder block for segmentation head"""
    def __init__(self, in_channels, out_channels, skip_channels=0):
        super().__init__()
        
        self.upsample = nn.Sequential( # Upsample block 2x
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),  
            nn.Conv2d(in_channels, out_channels, 3, padding=1),   
            nn.BatchNorm2d(out_channels),   
            nn.ReLU(inplace=True)   
        )  
        
        # Process concatenated features if skip connection exists (consider channel from skip)
        conv_in_channels = out_channels * 2 if skip_channels > 0 else out_channels   
        
        # Add projection for skip channels if they don't match decoder channels
        self.skip_proj = nn.Identity()
        if skip_channels > 0 and skip_channels != out_channels:
            self.skip_proj = nn.Sequential(   
                nn.Conv2d(skip_channels, out_channels, 1),   
                nn.BatchNorm2d(out_channels),   
                nn.ReLU(inplace=True)   
            )   
        
        self.conv = nn.Sequential(
            nn.Conv2d(conv_in_channels, out_channels, 3, padding=1),  
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip=None):
        x = self.upsample(x) # 2x of the input
        if skip is not None:
             # Project skip to match decoder channels if needed
            skip = self.skip_proj(skip)   

            if x.shape[2:] != skip.shape[2:]:   
                skip = F.interpolate(skip, size=x.shape[2:], mode='bilinear', align_corners=False)   
            x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class SegmentationHead(nn.Module):
    """Segmentation decoder network"""
    def __init__(
        self, 
        backbone_channels, 
        num_classes, 
        decoder_channels=[256, 128, 64, 32], 
        skip_channels=None
        ):
        super().__init__()
        
        # skip_channels: list of channels from backbone skip connections (low to high resolution)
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
            self.decoder_blocks.append( # <- add decoders to list
                DecoderBlock(decoder_channels[i], decoder_channels[i + 1], skip_channels=skip_ch)
            )
        
        # Final segmentation head
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(decoder_channels[-1], decoder_channels[-1], 3, padding=1),
            nn.BatchNorm2d(decoder_channels[-1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_channels[-1], num_classes, 1)   # outputs raw logits
            # num_classes of segmentation 20 in this case
        )

    def forward(self, features, skip_features=None):
        """
        Args:
            features: (B, C, H, W) - backbone features
            skip_features: list of (B, C_i, H_i, W_i) - skip connection features
        Returns:
            seg_logits: (B, num_classes, H_out, W_out) - segmentation logits 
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


class ClassificationHead(nn.Module): # Simple MLP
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
        return self.classifier(x)


class MultiTask_Seg_Class(nn.Module): # Actual used model mix all things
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
        seg_loss_scale: float = 1.0,   # imbalance scaling factor
    ):
        super().__init__()

        # Load backbone
        if pretrained:
            # Chose where to start
            #self.base_model = load_moco_model("./Models/moco_mixdata_best_model.pth")
            self.base_model = load_contrastive_model("./Models/mobilenet_v2_simclr_pretrain.pth")
        else:
            self.base_model = Model()

        self.backbone, backbone_output_dim = self.base_model.get_backbone()
        
        self.skip_channels = [96, 32, 24, 16] # Chosen to mach the dims

        # Shared feature processing for classification
        self.shared_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(backbone_output_dim, shared_hidden_dim),
            nn.BatchNorm1d(shared_hidden_dim),
            nn.ReLU(),
        )

        # =================== Heads ======================== 
        # Segmentation head with skip connections
        self.segmentation_head = SegmentationHead(
            backbone_channels=backbone_output_dim, # Pass the raw 1280 x 7 x 7
            num_classes=num_seg_classes,
            decoder_channels=decoder_channels,
            skip_channels=self.skip_channels,
        )

        # Classification head (works on global features)
        self.classification_head = ClassificationHead(
            input_dim=shared_hidden_dim, # Start from the linearized feature out of the shared
            num_classes=num_clf_classes,
            hidden_dim=classification_hidden_dim,
            dropout=dropout,
        )
        
         # Loss imbalance scaling parameter
        self.seg_loss_scale = seg_loss_scale   
        
        # Hook to extract intermediate features
        self.skip_features = []
        self._register_hooks() # Need for skips

    def _register_hooks(self):
        """
        Register forward hooks to extract skip connection features from MobileNetV2 
        not very optimized
        """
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