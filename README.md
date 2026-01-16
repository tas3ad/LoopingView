# LoopingView

🎬 **FILM Frame Interpolation Pipeline** for seamless video transitions.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
- [Quality Settings](#quality-settings)
- [Troubleshooting](#troubleshooting)

---

## 🎯 Overview

This project uses Google's **FILM** (Frame Interpolation for Large Motion) model to generate smooth interpolated frames between video clips, creating seamless transitions for looping video content.

### What it does:
1. Takes multiple video clips from a folder (e.g., `back_1.mp4`, `back_2.mp4`, ...)
2. Extracts frames from each video
3. Uses AI to predict/interpolate missing frames between consecutive clips
4. Merges everything into one smooth, seamless video

---

## 🛠️ Installation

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

# Install FFmpeg (for video processing)
sudo apt install ffmpeg -y
```

### Step 3: Install Python Dependencies

Navigate to the project and install requirements:
```bash
# Navigate to project (replace <your-username> with your Windows username)
cd "/mnt/c/Users/<your-username>/Desktop/Projects/Dig. Bild/LoopingView"

# Install dependencies (auto-installs when running, but you can pre-install)
pip install -r FILM/frame-interpolation/requirements.txt
```

### Optional: GPU Acceleration (Recommended)

For faster processing with NVIDIA GPU:
```bash
pip install tensorflow[and-cuda]
```

---

## 📁 Project Structure

```
LoopingView/
│
├── 📂 inter_clips/                    ← PUT YOUR INPUT VIDEOS HERE
│   ├── back/                          # Back camera videos
│   │   ├── back_1.mp4
│   │   ├── back_2.mp4
│   │   └── ...
│   └── front/                         # Front camera videos
│       ├── front_1.mp4
│       ├── front_2.mp4
│       └── ...
│
├── 📂 interpolated_material/          ← OUTPUT VIDEOS APPEAR HERE
│   ├── back_interpolated.mp4
│   └── front_interpolated.mp4
│
├── 📂 FILM/
│   └── frame-interpolation/
│       ├── lab.py                     # Main processing script
│       ├── requirements.txt           # Python dependencies
│       ├── photos/interp_job/         # Temporary working directory
│       └── pretrained_models/         # AI model weights
│
└── README.md
```

---

## 🚀 Quick Start

### 1. Prepare Your Videos

Place your video clips in the appropriate folder:
- **Back camera videos** → `inter_clips/back/` (named: `back_1.mp4`, `back_2.mp4`, ...)
- **Front camera videos** → `inter_clips/front/` (named: `front_1.mp4`, `front_2.mp4`, ...)

### 2. Open WSL Terminal

### 3. Navigate to Project

```bash
cd "/mnt/c/Users/<your-username>/Desktop/Projects/Dig. Bild/LoopingView"
```

### 4. Run the Script

```bash
# Process back camera videos
python3 FILM/frame-interpolation/lab.py -i back

# OR process front camera videos
python3 FILM/frame-interpolation/lab.py -i front
```

### 5. Find Your Output

The merged video will be saved at:
```
interpolated_material/back_interpolated.mp4
```
or
```
interpolated_material/front_interpolated.mp4
```

---

## 📖 Usage Guide

### Basic Commands

| Command | Description |
|---------|-------------|
| `python3 FILM/frame-interpolation/lab.py -i back` | Process back camera videos |
| `python3 FILM/frame-interpolation/lab.py -i front` | Process front camera videos |

### Command Line Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--input_folder` | `-i` | *Required* | Folder to process: `back` or `front` |
| `--times_to_interpolate` | | `3` | Interpolation quality (2-3 for CPU, 4-5 for GPU) |
| `--crf` | | `18` | Video quality (lower = better, 18 = visually lossless) |
| `--fps` | | `30` | Output video framerate |

### Examples

```bash
# Default processing (optimized for CPU)
python3 FILM/frame-interpolation/lab.py -i back

# Higher quality (slower, recommended for GPU)
python3 FILM/frame-interpolation/lab.py -i back --times_to_interpolate 4

# Fastest processing (fewer frames)
python3 FILM/frame-interpolation/lab.py -i back --times_to_interpolate 2

# Custom settings
python3 FILM/frame-interpolation/lab.py -i front --times_to_interpolate 4 --fps 24 --crf 20
```

---

## 📝 Video Naming Convention

**IMPORTANT:** Videos must follow this exact naming pattern:

```
{folder_name}_{number}.mp4
```

### ✅ Correct Examples:
| Folder | Video Names |
|--------|-------------|
| `inter_clips/back/` | `back_1.mp4`, `back_2.mp4`, `back_3.mp4`, ... |
| `inter_clips/front/` | `front_1.mp4`, `front_2.mp4`, `front_3.mp4`, ... |

### ❌ Incorrect Examples:
- `video1.mp4` (wrong prefix)
- `back1.mp4` (missing underscore)
- `back_01.mp4` (works, but keep it simple)

---

## ⚙️ Quality Settings

| Setting | Default | Range | Description |
|---------|---------|-------|-------------|
| `times_to_interpolate` | 3 | 1-6 | Higher = more interpolated frames (2^n + 1 frames) |
| `crf` | 18 | 0-51 | Lower = better quality (18 = visually lossless) |
| `fps` | 30 | 24-60 | Output video framerate |

### Quality vs Speed Trade-off

| `times_to_interpolate` | Frames Generated | Speed (CPU) | Speed (GPU) | Recommended For |
|------------------------|------------------|-------------|-------------|-----------------|
| 2 | 5 frames | ⚡ ~2 min | ⚡ Fast | Quick tests |
| 3 | 9 frames | ⚡ ~5 min | ⚡ Fast | **CPU default** |
| 4 | 17 frames | 🐌 ~15 min | Medium | GPU users |
| 5 | 33 frames | 🐢 ~30 min | Slow | High quality |
| 6 | 65 frames | ❌ Too slow | 🐢 Very Slow | Maximum quality |

---

## 🔧 Troubleshooting

### Common Issues & Solutions

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run: `pip install -r FILM/frame-interpolation/requirements.txt` |
| `ffmpeg: command not found` | Run: `sudo apt install ffmpeg` |
| `No such file or directory` | Check you're in the correct directory and video names are correct |
| Out of memory warnings | Normal on CPU, reduce `--times_to_interpolate` if crashes |
| Timeout/Deadline Exceeded | Fixed in latest version (uses direct model calls) |
| Slow processing | Use GPU, or reduce `--times_to_interpolate` to 2-3 |

### Check Your Setup

```bash
# Verify Python
python3 --version

# Verify FFmpeg
ffmpeg -version

# Verify you're in the right directory
ls inter_clips/back/
```

---

## 📄 License

This project uses Google's FILM model. See [FILM License](FILM/frame-interpolation/LICENSE) for details.

---

## 💡 Tips

- **First run?** Start with `--times_to_interpolate 3` for faster testing
- **Best quality?** Use default settings (no extra arguments)
- **GPU recommended** for processing large videos
- **Output folder is cleared** before each run - save important files elsewhere!
