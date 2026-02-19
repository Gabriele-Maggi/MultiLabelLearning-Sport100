# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

# Used for clean return of the feature for gradcam
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
import cv2
import numpy as np

class MultiTaskWrapper(torch.nn.Module):
    def __init__(self, model, task_name='fused'):
        super().__init__()
        self.model = model
        self.task_name = task_name

    def forward(self, x):
        # Unpack the tuple output from your model
        env, obj, typ, fused = self.model(x)
        
        # Return only the logits for the requested task
        if self.task_name == 'env':
            return env
        elif self.task_name == 'obj':
            return obj
        elif self.task_name == 'type':
            return typ
        elif self.task_name == 'fused':
            return fused
        else:
            raise ValueError(f"Unknown task: {self.task_name}")