import cv2
import numpy as np

# ================= CONFIG =================
INPUT_VIDEO = "gopro_video.mp4"
OUT_FRONT = "front.mp4"
OUT_BACK = "back.mp4"

# Detection is done on a smaller image for stability/speed
DETECT_SCALE = 0.25  # 25% size

# ROI tuned for your screenshot/video: small center vertical strip
ROI_X1, ROI_X2 = 0.48, 0.52
ROI_Y1, ROI_Y2 = 0.25, 0.75

# Black detection in HSV (strict)
LOWER_BLACK = np.array([0, 0, 0])
UPPER_BLACK = np.array([180, 255, 35])

# Hysteresis thresholds
ENTER_THRESHOLD = 4200  # square becomes "present"
EXIT_THRESHOLD = 3000   # square becomes "gone"

# Extra frames to ignore after square disappears (locks the angle)
COOLDOWN_FRAMES = 8
# =========================================

cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    print("ERROR: Cannot open input video:", INPUT_VIDEO)
    raise SystemExit(1)

fps = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out_front = cv2.VideoWriter(OUT_FRONT, fourcc, fps, (W, H))
out_back = cv2.VideoWriter(OUT_BACK, fourcc, fps, (W, H))

if not out_front.isOpened() or not out_back.isOpened():
    print("ERROR: Cannot create output videos.")
    raise SystemExit(1)

current_side = "front"
square_present = False
cooldown = 0

print("Processing... (outputs:", OUT_FRONT, "and", OUT_BACK, ")")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- detection on downscaled frame ---
    small = cv2.resize(frame, (0, 0), fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_BLACK, UPPER_BLACK)

    x1 = int(sw * ROI_X1)
    x2 = int(sw * ROI_X2)
    y1 = int(sh * ROI_Y1)
    y2 = int(sh * ROI_Y2)

    roi = mask[y1:y2, x1:x2]
    black_pixels = cv2.countNonZero(roi)

    # --- hysteresis state machine ---
    if not square_present:
        # enter square
        if black_pixels >= ENTER_THRESHOLD:
            square_present = True
            cooldown = COOLDOWN_FRAMES
        continue  # skip square frames

    else:
        # still in square, keep skipping until it’s really gone
        if black_pixels <= EXIT_THRESHOLD:
            cooldown -= 1
            if cooldown <= 0:
                square_present = False
                # toggle side exactly when square ends
                current_side = "back" if current_side == "front" else "front"
        continue  # skip square + cooldown frames

    # --- write frame to the current side ---
    if current_side == "front":
        out_front.write(frame)
    else:
        out_back.write(frame)

cap.release()
out_front.release()
out_back.release()

print("Done! Saved:", OUT_FRONT, "and", OUT_BACK)
