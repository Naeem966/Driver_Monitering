"""
Hybrid DB Model
-----------------------------------
Modified GoogLeNet (Inception v1) with:

- Transfer Learning
- LeakyReLU activation
- Additional Fully Connected layers
- Batch Normalization
- Dropout Regularization
- Global Average Pooling
- Multi-class classification (6 classes)

"""

import torch
import torch.nn as nn
import torchvision.models as models

class HybridDB(nn.Module):
    def __init__(self, num_classes=6):
        super(HybridDB, self).__init__()
        
        # Load GoogleNet (Inception V1) a
        googlenet = models.googlenet(weights=models.GoogLeNet_Weights.IMAGENET1K_V1)
        
        # Remove the last 5 layers (pooling, dropout, and FC)
        self.backbone = nn.Sequential(*list(googlenet.children())[:-5])
        
        
        self.custom_layers = nn.Sequential(
            # Conv block 1 (1x1 filters as claimed in paper)
            nn.Conv2d(832, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.1),
            
            # Conv block 2
            nn.Conv2d(512, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1),
            
            # Conv block 3
            nn.Conv2d(256, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1),
            
            # Global Average Pooling
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            
            # Dense layers for final classification
            nn.Linear(128, 512),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes) 
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.custom_layers(x)
        return x