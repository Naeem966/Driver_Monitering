from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from .transforms import get_train_transforms, get_val_transforms
from config import BATCH_SIZE

def get_dataloaders(data_dir):

    train_dataset = ImageFolder(
        root=f"{data_dir}/train",
        transform=get_train_transforms()
    )

    val_dataset = ImageFolder(
        root=f"{data_dir}/val",
        transform=get_val_transforms()
    )

    test_dataset = ImageFolder(
        root=f"{data_dir}/test",
        transform=get_val_transforms()
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    return train_loader, val_loader, test_loader