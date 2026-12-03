import torch
import torch.nn.functional as F
import pandas as pd
from pathlib import Path
import json
from accelerate import Accelerator
from tomosipo.torch_support import to_autograd
import numpy as np
import tomosipo as ts
from PIL import Image
from torch.utils.data import Dataset,DataLoader, random_split
from multitask_ct.data.data_import import import_data
from multitask_ct.ct.operators import ct_operator
from multitask_ct.ct.SIRT import normalization_matrices, sirt_method
from multitask_ct.models.classifier import CNNClassifier
from multitask_ct.utils.image_cropping import extract_crops, insert_crop
from multitask_ct.data.data_loader import FashionMnistDataset
from multitask_ct.utils.plots import images_plots, psnr_plots, ssim_plots, save_confusion_matrix
from multitask_ct.utils.logger import setup_logger
import matplotlib
import logging
from sklearn.metrics import confusion_matrix
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from torchvision import transforms

torch.backends.cudnn.enabled = False

accelerator = Accelerator()
device = accelerator.device

## seeds
seed = 29072000
torch.manual_seed(0)

# Model name
model_name = "cnn_classifier_mnist_noisy_best"

# Directories
checkpoint_dir = Path("checkpoints/classifier")
image_dir = Path("experiments/Results/DPS/unconditional")

# Paths
checkpoint_path = checkpoint_dir / f"{model_name}.pt"
config_path = checkpoint_dir / f"{model_name.replace('_best', '')}_config.json"

# Load configuration
with open(config_path, "r") as f:
    config = json.load(f)

# Load checkpoint
checkpoint = torch.load(checkpoint_path,map_location="cpu")

# LOAD CLASSIFIER 
model = CNNClassifier(noise_aware=False)

if isinstance(checkpoint, dict) and "model" in checkpoint:
    model.load_state_dict(checkpoint["model"])
else:
    model.load_state_dict(checkpoint)

model.eval() 
for p in model.parameters():
   p.requires_grad_(False)

model = model.to("cuda")


# --------------------------------------------------
# Dataset
# --------------------------------------------------

class PTDataset(Dataset):

    def __init__(self, image_dir):
        self.image_dir = Path(image_dir)

        self.image_paths = sorted(
            path for path in self.image_dir.glob("*.pt")
            if "DPS" in path.name
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]

        image = torch.load(
            image_path,
            map_location="cpu",
            weights_only=True
        )

        return image.float(), image_path.name


dataset = PTDataset(image_dir=image_dir)

dataloader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)


# --------------------------------------------------
# Inference
# --------------------------------------------------

results = []

with torch.no_grad():

    for images, filenames in dataloader:

        images = images.to(device)

        logits = model(images)

        probabilities = torch.softmax(logits, dim=1)

        predictions = torch.argmax(probabilities, dim=1)

        confidences = torch.max(probabilities, dim=1).values

        for filename, prediction, confidence in zip(
            filenames, predictions.cpu(), confidences.cpu()
        ):
            results.append({
                "filename": filename,
                "predicted_digit": prediction.item(),
                "confidence": confidence.item()
            })

df = pd.DataFrame(results)

print(df)