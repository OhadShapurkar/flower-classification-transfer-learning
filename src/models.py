"""Transfer-learning models: VGG19 (ImageNet) and YOLOv5 backbone (COCO) with a 102-class head."""
import contextlib
import io
import sys

import torch
import torch.nn as nn
from torchvision import models


def build_vgg19_model(num_classes=102):
    """Pretrained VGG19 with frozen conv backbone and a new final linear layer."""
    model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
    for param in model.features.parameters():
        param.requires_grad = False
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


class YOLOv5Backbone(nn.Module):
    """Pretrained YOLOv5 detector used as a feature extractor (output of the layer before Detect)."""

    def __init__(self, yolo_variant="yolov5s", pretrained=True, freeze=True):
        super().__init__()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            hub_model = torch.hub.load("ultralytics/yolov5", yolo_variant, pretrained=pretrained)
            if "utils.general" in sys.modules and hasattr(sys.modules["utils.general"], "LOGGER"):
                sys.modules["utils.general"].LOGGER.setLevel(50)

        self.det = hub_model.model
        if freeze:
            for p in self.det.parameters():
                p.requires_grad = False

        self._feat = None

        def _hook(_, __, output):
            self._feat = output

        self.det.model.model[-2].register_forward_hook(_hook)

    def forward(self, x):
        self._feat = None
        _ = self.det(x)
        return self._feat


class YOLOv5Classifier(nn.Module):
    """YOLOv5 backbone + global average pooling + linear classification head."""

    def __init__(self, num_classes=102, yolo_variant="yolov5s", pretrained=True, freeze_backbone=True):
        super().__init__()
        self.backbone = YOLOv5Backbone(yolo_variant, pretrained, freeze_backbone)
        self.classifier = None
        self.num_classes = num_classes

    def init_head(self, img_size, device):
        with torch.no_grad():
            feat = self.backbone(torch.zeros(1, 3, img_size, img_size, device=device))
            if feat is None:
                raise RuntimeError("Backbone feature extraction failed (hook returned None).")
            feat_dim = feat.mean(dim=(2, 3)).shape[1]
        self.classifier = nn.Linear(feat_dim, self.num_classes).to(device)

    def forward(self, x):
        pooled = self.backbone(x).mean(dim=(2, 3))
        return self.classifier(pooled)


def unfreeze_last_yolo_layers(model_yolo, n_last=30):
    for layer in list(model_yolo.backbone.det.model.model)[-n_last:]:
        for p in layer.parameters():
            p.requires_grad = True
