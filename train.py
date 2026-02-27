import torch
import torch.nn as nn
import torch.optim as optim
from config import *
from dataset import get_dataloaders
from VGG_16 import get_vgg16_model
from hybriddb_model import HybridDB
from trainer import train_model

def main():

    train_loader, val_loader, _ = get_dataloaders("dataset")

    print("Training VGG16...")
    vgg = get_vgg16_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(vgg.parameters(), lr=LR_VGG)

    train_model(vgg, train_loader, val_loader,
                criterion, optimizer,
                EPOCHS_VGG, DEVICE)

    torch.save(vgg.state_dict(), "checkpoints/vgg16.pth")

    print("Training Hybrid DB...")
    hybrid = HybridDB()
    optimizer = optim.SGD(hybrid.parameters(), lr=LR_HYBRID, momentum=0.9)

    train_model(hybrid, train_loader, val_loader,
                criterion, optimizer,
                EPOCHS_HYBRID, DEVICE)

    torch.save(hybrid.state_dict(), "checkpoints/hybrid_db.pth")

if __name__ == "__main__":
    main()