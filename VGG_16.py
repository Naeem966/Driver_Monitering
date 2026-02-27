import torch.nn as nn
from torchvision import models
from config import NUM_CLASSES, DROPOUT

def get_vgg16_model():

    model = models.vgg16(pretrained=True)

    for param in model.features.parameters():
        param.requires_grad = False

    model.classifier[6] = nn.Sequential(
        nn.Linear(4096, 1024),
        nn.ReLU(),
        nn.Dropout(DROPOUT),
        nn.Linear(1024, NUM_CLASSES)
    )

    return model