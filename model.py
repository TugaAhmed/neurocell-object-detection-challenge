
import torch

from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
)

from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from configs import *


def create_model(pretrained=True):

    weights = (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        if pretrained else None
    )

    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=weights,
        min_size=MIN_SIZE,
        max_size=MAX_SIZE,
        box_detections_per_img=DETECTIONS_PER_IMAGE
    )

    # Replace the original classification head
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        NUM_CLASSES
    )

    return model
