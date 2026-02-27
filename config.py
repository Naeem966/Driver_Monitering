import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 6
IMAGE_SIZE = 300  
BATCH_SIZE = 32
HYBRID_BATCH_SIZE = 10


EPOCHS_VGG = 50
EPOCHS_HYBRID = 60

LR_VGG = 0.001
LR_HYBRID = 0.01  

CLASS_NAMES = ["Normal", "Drinking_Eating", "Drowsy", "Injured", "Depressed", "Calling"]