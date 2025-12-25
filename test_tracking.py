from YoloV7Model import YoloV7Model
import cv2
import time

video_path = r'./video/short/output.mp4'
model = YoloV7Model(r'./yolov7.pt')
cap = cv2.VideoCapture(video_path)
frames = []

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)

frame = frames[:200]
start = time.perf_counter()
results = model.process(frames, track=True)
end = time.perf_counter()
print(f"Processing time for {len(frames)} frames: {end - start:.2f} seconds")
for i, res in enumerate(results):
    print(f"Frame {i} results shape: {res.shape}")
    # Optionally, display results
    frame = model.plot_results(frames[i], res, show_trajectories=False)
    cv2.imshow("Tracked Frame", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()