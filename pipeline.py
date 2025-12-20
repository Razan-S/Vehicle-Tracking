from boxmot import (
    BoostTrack, BotSort, HybridSort,
    StrongSort, DeepOcSort, ByteTrack,
    OcSort
)
import cv2
import torch
import numpy as np
from pathlib import Path

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load detector with pretrained weights and preprocessing transforms
# weights = 
# detector = 
# detector.to(device).eval()
# transform = weights.transforms()

if __name__ == "__main__":
    algo = str(input("Enter tracking algorithm (boosttrack, botsort, hybridsort, strongsort, deepocsort, bytetrack, ocsort): ")).lower()

    match algo:
        case "boosttrack":
            tracker = BoostTrack()
        case "botsort":
            tracker = BotSort()
        case "hybridsort":
            tracker = HybridSort()
        case "strongsort":
            tracker = StrongSort()
        case "deepocsort":
            tracker = DeepOcSort()
        case "bytetrack":
            tracker = ByteTrack()
        case "ocsort":
            tracker = OcSort()
        case _:
            raise ValueError(f"Unknown tracking algorithm: {algo}")

    print(f"Initialized {algo.capitalize()}:", tracker)