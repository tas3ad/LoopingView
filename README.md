# LoopingView
**Video Processing Pipeline for Rotating Camera Footage**

---

## Overview

LoopingView is a comprehensive video processing pipeline designed for dual-view GoPro footage where the camera continuously rotates, capturing alternating front and back views. The pipeline automatically separates these views, stabilizes them, removes outliers, and creates smooth looping videos using AI-powered frame interpolation.

### What it does:

1. **Segment Extraction** - Extracts a specific time segment from the source video
2. **View Separation** - Detects black marker frames and splits the video into front/back segments
3. **Outlier Cleanup** - Removes videos with significantly fewer frames (incomplete captures)
4. **FOV Stabilization** - Reduces field of view and applies a moving crop window to counter camera rotation
5. **FILM Interpolation** - Uses Google's FILM model to generate smooth transitions between clips

---

## Authors

| Step | Module | Author |
|------|--------|--------|
| Project Lead | - | Moh'd Halhouli, Taha Ass'ad, Mohammad Mahdi Maktabi |
| Step 0: Segment Extraction | `extract_segment.py` | Moh'd Halhouli |
| Step 1: View Separation | `view_separation.py` | Mohammad Mahdi Maktabi |
| Step 2: Outlier Cleanup | `cleanup_outliers.py` | Moh'd Halhouli |
| Step 3: FOV Processing | `fov_stabilizer.py` | Moh'd Halhouli |
| Step 4: FILM Interpolation | `film_interpolate.py` | Taha Ass'ad |

---

## Installation

### Step 1: Install WSL (Windows Subsystem for Linux)

Open **PowerShell as Administrator** and run:
```powershell
wsl --install
```
Restart your computer after installation.

### Step 2: Install Required Tools in WSL

Open WSL terminal and run:
```bash
# Update package list
sudo apt update

# Install Python
sudo apt install python3 python3-pip python3-venv -y

# Install nvidia-cuda-toolkit (required for GPU acceleration)
sudo apt install nvidia-cuda-toolkit -y
```

### Step 3: Clone the Repository

```bash
cd ~
git clone https://github.com/google-research/frame-interpolation.git LoopingView
cd LoopingView
```

### Step 4: Create Virtual Environment & Install Dependencies

```bash
# Create virtual environment
python3 -m venv venv-loopingview

# Activate virtual environment
source venv-loopingview/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 5: Clone the FILM Repository

```bash
cd ~/LoopingView
git clone https://github.com/google-research/frame-interpolation FILM
```

> **Note:** The FILM pretrained model will be automatically downloaded from Google Drive on first run.

### Step 6: Download the Input Video (This step is optional if you want to test another input video)

Link to the Cloud: https://cloud.tu-braunschweig.de/s/RSA7nWe9fNjJAkq

Save the video under `/inputs/` as `original_gopro.mp4`

---

## Project Structure

```
LoopingView/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── inputs/                    # Input videos go here
│   └── original_gopro.mp4     # Source video
├── outputs/                   # All generated outputs
│   ├── sep_videos/            # Step 1: Separated front/back clips
│   │   ├── front/             # Front view segments
│   │   ├── back/              # Back view segments
│   │   └── debug_videos/      # Debug overlays (optional)
│   ├── moveless_videos/       # Step 3: Stabilized videos
│   │   ├── front/             # Stabilized front segments
│   │   ├── back/              # Stabilized back segments
│   │   └── debug/             # Debug outputs
│   └── interpolated_videos/   # Step 4: Final interpolated videos
│       ├── front_interpolated.mp4
│       ├── back_interpolated.mp4
│       └── _temp/             # Temporary processing files
├── src/                       # Source code
│   ├── main.py                # Main pipeline orchestrator
│   ├── extract_segment.py     # Step 0: Video segment extraction
│   ├── view_separation.py     # Step 1: Front/back view separation
│   ├── cleanup_outliers.py    # Step 2: Outlier video removal
│   ├── fov_stabilizer.py      # Step 3: FOV-based stabilization
│   └── film_interpolate.py    # Step 4: FILM frame interpolation
├── FILM/                      # Google's FILM frame interpolation
│   └── pretrained_models/     # Downloaded automatically
└── venv-loopingview/          # Python virtual environment
```

---

## Quick Start

### 1. Prepare Your Video

Place your GoPro video in the `inputs/` folder as `original_gopro.mp4`.

### 2. Activate Environment & Navigate to Project

```bash
cd ~/LoopingView
source venv-loopingview/bin/activate
```

### 3. Run the Pipeline

```bash
cd src
python main.py
```

> ⚠️ **Warning:** The pipeline will delete the `outputs/` folder before each run. Save any important files elsewhere!

### 4. Find Your Output

After the pipeline completes, find your videos in:
- **Interpolated videos:** `outputs/interpolated_videos/front_interpolated.mp4` and `back_interpolated.mp4`
- **Stabilized clips:** `outputs/moveless_videos/front/` and `back/`
- **Separated segments:** `outputs/sep_videos/front/` and `back/`

---

## Pipeline Details

### Step 0: Segment Extraction (`extract_segment.py`)

Extracts a specific time segment from the source video using FFmpeg with lossless stream copying.

**Configuration (in `main.py`):**
```python
extract_config = ExtractSegmentConfig(
    input_video="inputs/original_gopro.mp4",
    output_video="inputs/seg_gopro_video.mp4",
    start_time="00:06:09",
    end_time="00:06:23",
)
```

### Step 1: View Separation (`view_separation.py`)

Detects black marker frames (indicating camera rotation transitions) and separates the video into alternating front/back segments.

**How it works:**
- Analyzes a Region of Interest (ROI) for black pixels
- When black pixel ratio exceeds threshold (marker detected), stops current segment
- When marker ends, starts new segment with toggled view (front ↔ back)

**Configuration:**
```python
view_separation_config = ViewSeparationConfig(
    roi_x=870, roi_y=400,      # ROI position
    roi_w=930, roi_h=600,      # ROI size
    black_thresh=90,           # Pixel darkness threshold (0-255)
    marker_ratio=0.60,         # Ratio to trigger marker detection
    start_mode="front",        # Starting view mode
)
```

### Step 2: Outlier Cleanup (`cleanup_outliers.py`)

Removes videos with significantly fewer frames than the median, which typically indicates incomplete captures at the start/end of recording.

**Algorithm:**
1. Calculate frame counts for all videos
2. Compute median frame count
3. Delete first/last videos if frames < median / threshold_divisor

### Step 3: FOV Stabilization (`fov_stabilizer.py`)

Applies a "moving crop window" technique to stabilize rotating camera footage:

1. **Reduce FOV:** Crop a smaller region (e.g., 70% width)
2. **Move Crop Window:** Shift opposite to camera rotation direction
3. **Pause-Bounce:** Pause at edges, then reverse direction

**Front Camera Config:**
```python
front_config = FOVStabilizerConfig(
    fov_scale_x=0.7,                    # Keep 70% width
    movement_direction=MovementDirection.RIGHT,
    movement_speed=35.0,                # Pixels per frame
    pause_frames=4,                     # Pause at edges
)
```

**Back Camera Config:**
```python
back_config = FOVStabilizerConfig(
    fov_scale_x=0.8,                    # Keep 80% width
    movement_direction=MovementDirection.LEFT,
    movement_speed=37.0,
    pause_frames=6,
)
```

### Step 4: FILM Interpolation (`film_interpolate.py`)

Uses Google's FILM (Frame Interpolation for Large Motion) model to generate smooth transitions between video clips.

**Frame Generation Formula:** `frames_per_gap = 2^n + 1`
- `n=5` → 33 frames per gap (~0.55s at 60fps)
- `n=6` → 65 frames per gap (~1.08s at 60fps)

**Configuration:**
```python
# Front videos
config = FilmInterpolatorConfig(
    times_to_interpolate=5,    # 33 frames per gap
    duplicate_frames=11,       # Additional slow-down frames
)

# Back videos
config = FilmInterpolatorConfig(
    times_to_interpolate=6,    # 65 frames per gap
    duplicate_frames=2,
)
```

---

## Configuration Guide

All major configurations are set in `src/main.py`. Key parameters to adjust:

| Parameter | Location | Description |
|-----------|----------|-------------|
| `start_time`, `end_time` | `run_extract_segment()` | Time segment to extract |
| `roi_x`, `roi_y`, `roi_w`, `roi_h` | `run_view_separation()` | Black marker detection region |
| `black_thresh`, `marker_ratio` | `run_view_separation()` | Marker detection sensitivity |
| `fov_scale_x`, `movement_speed` | `run_fov_processing()` | Stabilization parameters |
| `times_to_interpolate` | `run_film_interpolation()` | Interpolation quality |

---

## Common Issues & Solutions

### CUDA/GPU Not Detected
```bash
# Verify CUDA installation
nvidia-smi
nvcc --version
```

### FILM Model Download Fails
Manually download from: https://drive.google.com/drive/folders/1q8110-qp225asX3DQvZnfLfJPkCHmDpy

Place in: `FILM/pretrained_models/film_net/Style/saved_model/`

### Out of Memory (OOM) During Interpolation
- Reduce `times_to_interpolate` value
- Process fewer videos at once
- Use a GPU with more VRAM

### Black Marker Not Detected
- Adjust `roi_x`, `roi_y`, `roi_w`, `roi_h` to cover the marker area
- Lower `marker_ratio` (e.g., 0.5) for more sensitive detection
- Increase `black_thresh` if marker isn't pure black

---

## Dependencies

Key packages (see `requirements.txt` for full list):
- `tensorflow[and-cuda]>=2.16.0` - Deep learning framework
- `opencv-python>=4.12.0` - Image and video processing
- `imageio-ffmpeg>=0.6.0` - FFmpeg bindings
- `numpy>=2.2.6` - Numerical operations
- `natsort>=8.1.0` - Natural sorting for file names
- `gdown>=4.5.4` - Google Drive downloads

---

## License


---

## Tips

- **Best quality?** Use default settings - they're optimized for the provided GoPro footage
- **⚠️ Output folder is cleared** before each run - save important files elsewhere!
- **Debug mode:** Enable `debug_overlay=True` to visualize ROI and detection
- **Processing time:** FILM interpolation is GPU-intensive; expect 5-15 minutes per folder

