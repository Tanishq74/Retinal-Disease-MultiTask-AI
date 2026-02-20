import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class RetinalDataset(Dataset):
    def __init__(self, metadata_csv, transform=None):
        """
        metadata_csv: path to unified_metadata.csv
        transform: torchvision transforms
        """
        self.data = pd.read_csv(metadata_csv)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        image_path = row['image_path']
        disease_label = row['disease_label']
        severity_label = row['severity_label']
        dataset_type = row['dataset']

        # Load image
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Convert labels to tensors
        disease_label = torch.tensor(disease_label, dtype=torch.long)

        # If severity is NaN (ODIR case), set dummy value -1
        if pd.isna(severity_label):
            severity_label = torch.tensor(-1, dtype=torch.long)
        else:
            severity_label = torch.tensor(int(severity_label), dtype=torch.long)

        return image, disease_label, severity_label, dataset_type


# Default image transforms
def get_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
