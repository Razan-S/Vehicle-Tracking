import sys
from random import randint
from pathlib import Path
import cv2, torch, numpy as np
from boxmot import (
    BoostTrack, BotSort, HybridSort,
    StrongSort, DeepOcSort, ByteTrack,
    OcSort
) 
from torch.serialization import add_safe_globals
import torch.nn as nn

Y7_DIR = Path("yolov7")
sys.path.append(str(Y7_DIR))
from utils.general import non_max_suppression, scale_coords
from utils.datasets import letterbox
from utils.torch_utils import select_device
from models.yolo import Model
from models.common import Conv

add_safe_globals([Model, nn.Sequential])


DEVICE = select_device()
WEIGHTS = "yolov7.pt"

def select_tracker():
    track = ["boosttrack", "botsort", "hybridsort", "strongsort", "deepocsort", "bytetrack", "ocsort"]
    # random = randint(0, len(track) - 1)
    random = 6

    print(f"Selected tracker: {track[random]}")
    if track[random] == "boosttrack":
        return BoostTrack(reid_weights=Path("osnet_x0_25_msmt17.pt"), device=DEVICE, half=False)
    elif track[random] == "botsort":
        return BotSort(reid_weights=Path("osnet_x0_25_msmt17.pt"), device=DEVICE, half=False)
    elif track[random] == "hybridsort":
        return HybridSort(reid_weights=Path("osnet_x0_25_msmt17.pt"), device=DEVICE, half=False)
    elif track[random] == "strongsort":
        return StrongSort(reid_weights=Path("osnet_x0_25_msmt17.pt"), device=DEVICE, half=False)
    elif track[random] == "deepocsort":
        return DeepOcSort(reid_weights=Path("osnet_x0_25_msmt17.pt"), device=DEVICE, half=False)
    elif track[random] == "bytetrack":
        return ByteTrack(device=DEVICE, half=False)
    elif track[random] == "ocsort":
        return OcSort(reid_weights=Path("osnet_x0_25_msmt17.pt"), device=DEVICE, half=False)

# load detector with torch.load directly
ckpt = torch.load(WEIGHTS, map_location=DEVICE, weights_only=False)
model = ckpt['ema' if ckpt.get('ema') else 'model'].float().fuse().eval()

# Compatibility updates for PyTorch versions
for m in model.modules():
    if type(m) in [nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU]:
        m.inplace = True
    elif type(m) is nn.Upsample:
        m.recompute_scale_factor = None
    elif type(m) is Conv:
        m._non_persistent_buffers_set = set()
model.eval()

tracker = select_tracker()
cap = cv2.VideoCapture(Path("video/short/output.mp4"))

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # preprocess
    img0 = frame.copy()
    img = letterbox(img0, 640, stride=32, auto=True)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(DEVICE).float() / 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    # forward + NMS
    with torch.no_grad():
        pred = model(img)[0]
    pred = non_max_suppression(pred, conf_thres=0.5, iou_thres=0.45, classes=None, agnostic=False)[0]

    detections_list = []
    if pred is not None and len(pred):
        pred[:, :4] = scale_coords(img.shape[2:], pred[:, :4], img0.shape).round()
        for *xyxy, conf, cls in pred.tolist():
            x1, y1, x2, y2 = xyxy
            detections_list.append([x1, y1, x2, y2, conf, int(cls)])
    detections = np.array(detections_list) if detections_list else np.empty((0, 6))

    res = tracker.update(detections, img0)
    tracker.plot_results(img0, show_trajectories=True)

    cv2.imshow("YOLOv7 + BoXMOT", img0)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()