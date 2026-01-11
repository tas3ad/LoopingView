import cv2
import numpy as np

INPUT_VIDEO = "gopro_video.mp4"
OUTPUT_VIDEO = "filtered_video.mp4"

cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    print("ERROR: Cannot open video")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))
if not out.isOpened():
    print("ERROR: Cannot create output video")
    exit()

# STRICT black
lower_black = np.array([0, 0, 0])
upper_black = np.array([180, 255, 35])

kernel = np.ones((15, 15), np.uint8)

print("Processing...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_black, upper_black)

    # Clean noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    h, w = frame.shape[:2]

    x1 = int(w * 0.4)
    x2 = int(w * 0.6)
    y1 = int(h * 0.15)
    y2 = int(h * 0.85)

    roi = mask[y1:y2, x1:x2]
    black_pixels = cv2.countNonZero(roi)

    # IMPORTANT: much higher threshold
    if black_pixels > 50000:
        continue

    out.write(frame)

cap.release()
out.release()

print("Done. Saved:", OUTPUT_VIDEO)
