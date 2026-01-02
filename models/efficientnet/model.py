import timm
import torch.nn as nn

class EfficientNetB0(nn.Module):
    def __init__(self):
        super().__init__()

        # Feature extractor (no classifier)
        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            num_classes=0   # <-- IMPORTANT
        )

        in_features = self.backbone.num_features

        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x
