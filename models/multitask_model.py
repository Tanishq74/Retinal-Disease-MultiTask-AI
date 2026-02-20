import torch
import torch.nn as nn
import torchvision.models as models


class MultiTaskResNet50(nn.Module):
    def __init__(self, num_disease_classes=5, num_severity_classes=5):
        super(MultiTaskResNet50, self).__init__()

        # Load pretrained ResNet50
        self.backbone = models.resnet50(weights=None)

        # Remove original fully connected layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # Disease classification head
        self.disease_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_disease_classes)
        )

        # Severity classification head
        self.severity_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_severity_classes)
        )

    def forward(self, x):
        features = self.backbone(x)

        disease_output = self.disease_head(features)
        severity_output = self.severity_head(features)

        return disease_output, severity_output
