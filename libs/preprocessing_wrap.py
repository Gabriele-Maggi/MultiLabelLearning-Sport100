# Authors: Alessandro Verdi & Gabriele Maggi  
# Date: 2026-02
# Visual Information Processing and Management - University of Milano-Bicocca

# Used to insert the processing module as first step for the MLL
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from libs.preprocessing_module import *
from libs.multitask_model import *

class PreprocessingWrapper(nn.Module):
    def __init__(self, base_model, load_pret=None):
        super().__init__()
        self.base_model = base_model
        if load_pret is not None:
            state_dict = torch.load(load_pret, weights_only=False)
            self.base_model.load_state_dict(state_dict)
            print("Model loaded successfully!")

        self.pipeline = AdaptivePreprocessor()

    def forward(self, x):
        x = self.pipeline(x)
        return self.base_model(x)