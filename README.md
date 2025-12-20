# Vehicle Tracking

Lightweight demo for running YOLOv7 detection with BoXMOT multi-object trackers on a webcam or video file. The repo already contains the YOLOv7 sources under `yolov7/` and sample video clips under `video/short/`.

## Quick start

```sh
# (optional) create and activate a venv
python -m venv venv
./venv/Scripts/activate

# install dependencies
pip install -r requirements.txt

# fetch detector and ReID weights (skip if already downloaded)
wget https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt
wget https://github.com/mikel-brostrom/yolo_tracking/releases/download/v0.1/osnet_x0_25_msmt17.pt
```

## Running the demos

- YOLOv7 + BoXMOT on sample video: `python test2.py`
	- Reads `video/short/output.mp4`, runs YOLOv7 detection on GPU if available, feeds detections to a configurable BoXMOT tracker, and renders IDs/trajectories.
- TorchVision Faster R-CNN + BoostTrack on webcam: `python test.py`
	- Opens default camera, filters detections at 0.5 score, and tracks results live. Press `q` to exit.
- Tracker selection playground: `python pipeline.py`
	- Prompts for a tracker name and instantiates it (detection wiring intentionally stubbed for experimentation).

## Notes

- GPU is recommended; the code will fall back to CPU automatically but will be slower.
- If you move videos, update the path in [test2.py](test2.py).
- The YOLOv7 folder is vendored; no extra clone step is required unless you want to pull upstream updates.