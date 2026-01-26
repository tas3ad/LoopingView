#!/usr/bin/env python3
"""
================================================================================
FILM FRAME INTERPOLATOR - Cross-Video Interpolation Pipeline
================================================================================

ABSTRACT:
---------
This module provides cross-video frame interpolation using Google's FILM
(Frame Interpolation for Large Motion) neural network. It creates smooth 
transitions between consecutive video clips by interpolating frames between
the last frame of one video and the first frame of the next.

PROBLEM SOLVED:
---------------
When concatenating multiple video clips, there are often jarring jumps between
the end of one clip and the start of the next. This module uses FILM's neural
network to generate intermediate frames that create seamless transitions.

HOW IT WORKS:
-------------
1. EXTRACT BOUNDARY FRAMES: Get first/last frame from each video
   - Only extracts 2 frames per video (efficient)
   - Uses FFmpeg for high-quality extraction

2. INTERPOLATE TRANSITIONS: Generate frames between consecutive videos
   - Uses FILM to create intermediate frames
   - last_frame(video_N) → first_frame(video_N+1)
   - Recursive interpolation: 2^n - 1 new frames per transition

3. POST-PROCESS: Apply optional quality enhancements
   - Denoising to reduce interpolation artifacts
   - Bilateral filtering for smooth gradients
   - Sharpening to restore edge detail

4. CONCATENATE: Merge all videos with transitions
   - video_1 + transition_1_2 + video_2 + transition_2_3 + video_3 + ...
   - Outputs single seamless video per category (front_x.mp4 / back_x.mp4)

VISUAL REPRESENTATION:
----------------------
    Input Videos:
        front_1.mp4    front_2.mp4    front_3.mp4
           |              |              |
        [last]─────────[first]          |
                  ↓                     |
            transition_1_2             |
                                       |
                     [last]────────[first]
                              ↓
                        transition_2_3
    
    Output:
        front_x.mp4 = front_1 + transition_1_2 + front_2 + transition_2_3 + front_3

USE CASE - LOOPING VIEW PROJECT:
--------------------------------
This is the final step in the dual-camera 360° video pipeline:
1. view_separation.py: Separates front/back camera views
2. fov_stabilizer.py: Stabilizes rotating footage  
3. interpolate.py (THIS): Creates smooth transitions between clips

OUTPUT STRUCTURE:
-----------------
    interpolated_frames/
    ├── front/
    │   ├── boundary_frames/              # First/last frames of each video
    │   ├── transition_front_1_to_front_2/  # Interpolated transition frames
    │   └── transition_front_2_to_front_3/
    └── back/
        └── (same structure)

    outputs/interpolated_videos/
    ├── front/
    │   └── front_x.mp4   # Final concatenated video
    └── back/
        └── back_x.mp4

CONFIGURATION PARAMETERS:
-------------------------
- times_to_interpolate: Frames per transition (2→3 frames, 3→7 frames, 4→15 frames)
- output_fps: Target frame rate for output video
- video_quality_crf: H.264 quality (18=visually lossless, lower=better)
- enable_post_processing: Apply denoising/sharpening to interpolated frames
- keep_temp_frames: Keep interpolated frames for inspection

DEPENDENCIES:
-------------
- TensorFlow 2.x with FILM model
- OpenCV for image processing
- FFmpeg for video I/O
- NumPy for array operations

================================================================================
"""

import os
import sys

# Set CUDA memory allocator BEFORE importing TensorFlow
# cuda_malloc_async provides better memory management and reduces fragmentation
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'

import cv2
import glob
import gc
import shutil
import subprocess
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import gdown

import tensorflow as tf
import imageio_ffmpeg

# ================================================================================
# PATH CONFIGURATION
# ================================================================================
# Determine script location and set up paths for FILM imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
FILM_DIR = os.path.join(PROJECT_ROOT, "FILM")

# Add FILM directory to Python path for imports
sys.path.insert(0, FILM_DIR)

# Import FILM modules (these provide the neural network interpolation)
# Note: 'eval' is FILM's evaluation module (FILM/eval/), not Python's built-in eval()
# The imports below are resolved at runtime after sys.path.insert() above
from natsort import natsorted
from eval import interpolator as interpolator_lib  # type: ignore[import-not-found]
from eval import util as film_util  # type: ignore[import-not-found]


# ================================================================================
# CONSTANTS AND DEFAULTS
# ================================================================================

# Default paths relative to project root
DEFAULT_INPUT_DIR = "outputs/moveless_videos"      # From fov_stabilizer.py output
DEFAULT_OUTPUT_DIR = "outputs/interpolated_videos"  # Final interpolated output
DEFAULT_MODEL_PATH = os.path.join(FILM_DIR, "pretrained_models/film_net/Style/saved_model")

# Google Drive URL for downloading pretrained models
GDRIVE_MODEL_URL = "https://drive.google.com/drive/folders/1q8110-qp225asX3DQvZnfLfJPkCHmDpy"

# FFmpeg executable (using imageio-ffmpeg bundled version)
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Model parameters
DEFAULT_TIMES_TO_INTERPOLATE = 3   # 2^3 - 1 = 7 new frames per pair
DEFAULT_ALIGN = 64                  # Optimal alignment for FILM model
DEFAULT_BLOCK_HEIGHT = 1            # No patch subdivision (1x1)
DEFAULT_BLOCK_WIDTH = 1             # No patch subdivision (1x1)

# Video encoding parameters
DEFAULT_OUTPUT_FPS = 30             # Output video frame rate
DEFAULT_VIDEO_QUALITY_CRF = 18      # H.264 quality (18 = visually lossless)

# GPU Memory management
DEFAULT_GPU_MEMORY_LIMIT_MB = 4096  # Limit GPU memory to 4GB (adjust based on your GPU)

# Post-processing parameters
DEFAULT_DENOISE_STRENGTH = 5        # fastNlMeansDenoisingColored h parameter
DEFAULT_BILATERAL_D = 9             # Bilateral filter diameter
DEFAULT_BILATERAL_SIGMA = 75        # Bilateral filter sigma color/space
DEFAULT_SHARPEN_AMOUNT = 1.5        # Unsharp mask amount
DEFAULT_SHARPEN_SIGMA = 1.5         # Gaussian blur sigma for unsharp mask


# ================================================================================
# CONFIGURATION CLASSES
# ================================================================================

@dataclass
class InterpolatorConfig:
    """
    Configuration for FILM frame interpolation processing.
    
    This dataclass holds all parameters needed to process videos through
    the FILM interpolation pipeline. Default values provide good results
    for most use cases.
    
    PARAMETER GROUPS:
    -----------------
    
    1. INPUT/OUTPUT PATHS:
       - input_dir: Directory containing source videos (from fov_stabilizer)
       - output_dir: Directory for interpolated output videos
       - model_path: Path to FILM pretrained model
    
    2. INTERPOLATION PARAMETERS:
       - times_to_interpolate: Recursion depth (higher = more frames)
         Formula: new_frames_per_pair = 2^n - 1
         - 2 → 3 new frames (4x total)
         - 3 → 7 new frames (8x total)
         - 4 → 15 new frames (16x total)
         - 5 → 31 new frames (32x total)
       
       - align: Frame dimension alignment (must divide evenly)
         64 is optimal for FILM architecture
       
       - block_shape: [height, width] for patch processing
         [1, 1] = no subdivision (full frame at once)
         Higher values for very large images (4K+)
    
    3. VIDEO ENCODING:
       - output_fps: Target frame rate for output video
       - video_quality_crf: H.264 CRF value (0-51, lower=better)
         - 0: Lossless
         - 18: Visually lossless (recommended)
         - 23: Default FFmpeg quality
         - 28: Smaller file, visible artifacts
    
    4. POST-PROCESSING:
       - enable_post_processing: Apply quality enhancements?
       - denoise_strength: Noise reduction intensity (0-10)
       - bilateral_d: Bilateral filter diameter
       - bilateral_sigma: Bilateral filter sigma
       - sharpen_amount: Unsharp mask strength (1.0=none)
       - sharpen_sigma: Unsharp mask blur sigma
    
    5. DEBUG OPTIONS:
       - keep_temp_frames: Keep extracted/interpolated frames?
       - verbose: Print detailed progress information?
    
    USAGE EXAMPLE:
    --------------
    ```python
    config = InterpolatorConfig(
        input_dir="outputs/moveless_videos",
        output_dir="outputs/interpolated_videos",
        times_to_interpolate=3,
        output_fps=30,
        video_quality_crf=18
    )
    process_videos_with_cross_interpolation(config)
    ```
    """
    
    # ─────────────────────────────────────────────────────────────────────────
    # INPUT/OUTPUT PATHS
    # ─────────────────────────────────────────────────────────────────────────
    input_dir: str = DEFAULT_INPUT_DIR        # Source video directory
    output_dir: str = DEFAULT_OUTPUT_DIR      # Output directory
    model_path: str = DEFAULT_MODEL_PATH      # FILM model path
    
    # ─────────────────────────────────────────────────────────────────────────
    # INTERPOLATION PARAMETERS
    # ─────────────────────────────────────────────────────────────────────────
    # Number of recursive interpolation steps
    # Formula: output_frames = (input_frames - 1) * 2^times_to_interpolate + 1
    times_to_interpolate: int = DEFAULT_TIMES_TO_INTERPOLATE
    
    # Frame alignment for FILM model (must divide frame dimensions evenly)
    align: int = DEFAULT_ALIGN
    
    # Patch subdivision for very large images [height_blocks, width_blocks]
    # [1, 1] = process full frame at once (recommended for ≤1080p)
    block_shape: List[int] = field(default_factory=lambda: [DEFAULT_BLOCK_HEIGHT, DEFAULT_BLOCK_WIDTH])
    
    # ─────────────────────────────────────────────────────────────────────────
    # VIDEO ENCODING PARAMETERS
    # ─────────────────────────────────────────────────────────────────────────
    output_fps: int = DEFAULT_OUTPUT_FPS           # Target frame rate
    video_quality_crf: int = DEFAULT_VIDEO_QUALITY_CRF  # H.264 quality
    
    # ─────────────────────────────────────────────────────────────────────────
    # POST-PROCESSING PARAMETERS
    # ─────────────────────────────────────────────────────────────────────────
    enable_post_processing: bool = True            # Apply quality enhancements?
    denoise_strength: int = DEFAULT_DENOISE_STRENGTH
    bilateral_d: int = DEFAULT_BILATERAL_D
    bilateral_sigma: float = DEFAULT_BILATERAL_SIGMA
    sharpen_amount: float = DEFAULT_SHARPEN_AMOUNT
    sharpen_sigma: float = DEFAULT_SHARPEN_SIGMA
    
    # ─────────────────────────────────────────────────────────────────────────
    # GPU MEMORY MANAGEMENT
    # ─────────────────────────────────────────────────────────────────────────
    gpu_memory_limit_mb: int = DEFAULT_GPU_MEMORY_LIMIT_MB  # Max GPU memory in MB (0 = no limit)
    clear_memory_between_transitions: bool = True  # Clear GPU memory between each transition
    
    # ─────────────────────────────────────────────────────────────────────────
    # DEBUG OPTIONS
    # ─────────────────────────────────────────────────────────────────────────
    keep_temp_frames: bool = False   # Keep temporary frame directories?
    verbose: bool = True             # Print detailed progress?
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        # Ensure block_shape is a list
        if self.block_shape is None:
            self.block_shape = [DEFAULT_BLOCK_HEIGHT, DEFAULT_BLOCK_WIDTH]
        
        # Validate ranges
        if self.times_to_interpolate < 1:
            raise ValueError("times_to_interpolate must be at least 1")
        if self.times_to_interpolate > 6:
            print(f"[WARNING] times_to_interpolate={self.times_to_interpolate} "
                  "is very high and will be slow!")
        
        if not 0 <= self.video_quality_crf <= 51:
            raise ValueError("video_quality_crf must be between 0 and 51")


# ================================================================================
# GLOBAL INTERPOLATOR INSTANCE
# ================================================================================
# The FILM model is loaded once and reused for all interpolations.
# This significantly improves performance for batch processing.

_interpolator: Optional[interpolator_lib.Interpolator] = None


def get_interpolator(
    model_path: str = DEFAULT_MODEL_PATH,
    align: int = DEFAULT_ALIGN,
    block_shape: Optional[List[int]] = None
) -> interpolator_lib.Interpolator:
    """
    Get or create the FILM interpolator instance.
    
    The interpolator is loaded once and cached globally for reuse.
    This avoids repeatedly loading the model weights for each video.
    
    Args:
        model_path: Path to the FILM saved_model directory
        align: Alignment for frame dimensions (64 recommended)
        block_shape: [height, width] blocks for patch processing
    
    Returns:
        Initialized FILM Interpolator instance ready for use
    
    Raises:
        FileNotFoundError: If model_path does not exist
        RuntimeError: If model fails to load
    
    Example:
        >>> interpolator = get_interpolator()
        >>> mid_frame = interpolator(frame1, frame2, time=0.5)
    """
    global _interpolator
    
    if _interpolator is None:
        print("[INFO] Loading FILM model (this may take a moment)...")
        print(f"[INFO] Model path: {model_path}")
        
        block_shape = block_shape or [DEFAULT_BLOCK_HEIGHT, DEFAULT_BLOCK_WIDTH]
        
        try:
            _interpolator = interpolator_lib.Interpolator(
                model_path,
                align=align,
                block_shape=block_shape
            )
            print("[INFO] FILM model loaded successfully!")
        except Exception as e:
            raise RuntimeError(f"Failed to load FILM model: {e}")
    
    return _interpolator


def reset_interpolator(clear_memory: bool = True):
    """
    Reset the global interpolator instance and optionally clear GPU memory.
    
    Call this if you need to load a different model, change settings,
    or free up GPU memory between processing batches.
    
    Args:
        clear_memory: If True, also clear GPU memory after resetting.
    """
    global _interpolator
    _interpolator = None
    
    if clear_memory:
        clear_gpu_memory()
    
    print("[INFO] Interpolator reset. Will reload on next use.")


# ================================================================================
# MODEL DOWNLOAD
# ================================================================================

def ensure_model_exists(model_path: str = DEFAULT_MODEL_PATH) -> bool:
    """
    Ensure FILM model files exist, downloading them if necessary.
    
    Checks for required model files and automatically downloads from
    Google Drive if they are missing.
    
    Required files:
    - saved_model.pb
    - variables/variables.index
    - variables/variables.data-00000-of-00001
    
    Args:
        model_path: Path to the saved_model directory
    
    Returns:
        True if model exists (or was successfully downloaded), False otherwise
    """
    required_files = [
        os.path.join(model_path, "saved_model.pb"),
        os.path.join(model_path, "variables", "variables.index"),
        os.path.join(model_path, "variables", "variables.data-00000-of-00001"),
    ]
    
    # Check if all required files exist
    if all(os.path.exists(f) for f in required_files):
        return True
    
    # Model not found - download it
    print("[INFO] FILM model not found. Downloading...")
    output_dir = os.path.join(FILM_DIR, "pretrained_models")
    
    print(f"[INFO] Source: {GDRIVE_MODEL_URL}")
    print(f"[INFO] Destination: {output_dir}")
    print("[INFO] This may take a few minutes...\n")
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        gdown.download_folder(url=GDRIVE_MODEL_URL, output=output_dir, quiet=False)
        print("\n[INFO] Download complete!")
        return all(os.path.exists(f) for f in required_files)
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        print(f"[INFO] Please download manually from: {GDRIVE_MODEL_URL}")
        print(f"[INFO] And extract to: {output_dir}")
        return False


# ================================================================================
# GPU CONFIGURATION
# ================================================================================

def configure_gpu(memory_limit_mb: int = DEFAULT_GPU_MEMORY_LIMIT_MB):
    """
    Configure TensorFlow GPU settings for optimal performance and memory management.
    
    This function:
    1. Enables memory growth to prevent TF from allocating all GPU memory
    2. Optionally sets a hard memory limit to prevent WSL crashes
    3. Prints available GPU information
    4. Falls back gracefully to CPU if no GPU available
    
    Args:
        memory_limit_mb: Maximum GPU memory to use in MB. Set to 0 for no limit.
                        Recommended: 4096 for 8GB GPU, 2048 for 4GB GPU.
    
    Should be called once at startup before any TensorFlow operations.
    """
    gpus = tf.config.list_physical_devices('GPU')
    
    if gpus:
        try:
            for gpu in gpus:
                if memory_limit_mb > 0:
                    # Set hard memory limit (recommended for WSL stability)
                    tf.config.set_logical_device_configuration(
                        gpu,
                        [tf.config.LogicalDeviceConfiguration(memory_limit=memory_limit_mb)]
                    )
                    print(f"[INFO] GPU memory limited to {memory_limit_mb} MB")
                else:
                    # Just enable memory growth (allocate as needed)
                    tf.config.experimental.set_memory_growth(gpu, True)
                    print(f"[INFO] GPU memory growth enabled (no hard limit)")
            
            print(f"[INFO] Found {len(gpus)} GPU(s)")
            for i, gpu in enumerate(gpus):
                print(f"[INFO]   GPU {i}: {gpu.name}")
        except RuntimeError as e:
            print(f"[WARNING] GPU configuration failed: {e}")
            print(f"[WARNING] This may happen if TensorFlow has already been initialized.")
            print(f"[WARNING] Restart the Python process to apply GPU settings.")
    else:
        print("[INFO] No GPU found, using CPU (this will be slower)")


def clear_gpu_memory():
    """
    Clear GPU memory by running garbage collection and clearing TensorFlow caches.
    
    Call this between heavy operations to prevent memory accumulation.
    Particularly important in WSL where memory management can be problematic.
    """
    # Clear Python garbage
    gc.collect()
    
    # Clear TensorFlow/Keras backend session
    try:
        tf.keras.backend.clear_session()
    except Exception:
        pass
    
    # Force garbage collection again after clearing session
    gc.collect()
    
    print("[INFO] GPU memory cleared")


# ================================================================================
# POST-PROCESSING
# ================================================================================

def post_process_frame(
    frame: np.ndarray,
    config: InterpolatorConfig
) -> np.ndarray:
    """
    Apply quality enhancement post-processing to an interpolated frame.
    
    This function applies a sequence of filters to reduce interpolation
    artifacts and improve visual quality:
    
    1. DENOISE: Remove high-frequency noise from interpolation
       - Uses fastNlMeansDenoisingColored for color images
       - Preserves edges while smoothing noise
    
    2. BILATERAL FILTER: Smooth gradients while preserving edges
       - Removes banding artifacts in smooth regions
       - Edge-preserving smoothing prevents blur
    
    3. SHARPEN: Restore edge definition
       - Unsharp mask technique
       - Controlled by sharpen_amount parameter
    
    Args:
        frame: Input frame as float32 array in range [0, 1]
        config: InterpolatorConfig with post-processing parameters
    
    Returns:
        Post-processed frame as float32 array in range [0, 1]
    
    Note:
        The frame is converted to uint8 for OpenCV processing,
        then back to float32 for consistency with FILM pipeline.
    """
    # Convert from float32 [0,1] to uint8 [0,255] for OpenCV
    img_uint8 = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1: DENOISE
    # ─────────────────────────────────────────────────────────────────────────
    # fastNlMeansDenoisingColored parameters:
    # - h: Filter strength for luminance (higher = more denoising)
    # - hForColorComponents: Filter strength for color
    # - templateWindowSize: Size of template patch (should be odd)
    # - searchWindowSize: Size of area to search for similar patches
    denoised = cv2.fastNlMeansDenoisingColored(
        img_uint8,
        None,
        h=config.denoise_strength,
        hForColorComponents=config.denoise_strength,
        templateWindowSize=7,
        searchWindowSize=21
    )
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2: BILATERAL FILTER
    # ─────────────────────────────────────────────────────────────────────────
    # Bilateral filter parameters:
    # - d: Diameter of pixel neighborhood (use -1 for auto from sigmaSpace)
    # - sigmaColor: Filter sigma in color space
    # - sigmaSpace: Filter sigma in coordinate space
    smooth = cv2.bilateralFilter(
        denoised,
        d=config.bilateral_d,
        sigmaColor=config.bilateral_sigma,
        sigmaSpace=config.bilateral_sigma
    )
    
    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3: SHARPEN (Unsharp Mask)
    # ─────────────────────────────────────────────────────────────────────────
    # Unsharp mask: sharpened = original + amount * (original - blurred)
    # Equivalent to: sharpened = (1 + amount) * original - amount * blurred
    gaussian = cv2.GaussianBlur(smooth, (0, 0), config.sharpen_sigma)
    sharpened = cv2.addWeighted(
        smooth,
        config.sharpen_amount,
        gaussian,
        -(config.sharpen_amount - 1.0),
        0
    )
    
    # Clip to valid range
    sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
    
    # Convert back to float32 [0,1] for FILM pipeline
    return sharpened.astype(np.float32) / 255.0


# ================================================================================
# VIDEO FILE DISCOVERY
# ================================================================================

def get_video_files(directory: str) -> List[str]:
    """
    Find all video files in a directory.
    
    Searches for common video formats: .mp4, .avi, .mov, .mkv, .webm
    
    Args:
        directory: Path to search for videos
    
    Returns:
        Sorted list of absolute paths to video files found
    """
    if not os.path.exists(directory):
        return []
    
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    
    files = []
    for filename in os.listdir(directory):
        ext = os.path.splitext(filename)[1].lower()
        if ext in video_extensions:
            files.append(os.path.join(directory, filename))
    
    return natsorted(files)


# ================================================================================
# CROSS-VIDEO INTERPOLATION (BETWEEN CONSECUTIVE VIDEOS)
# ================================================================================

def extract_first_last_frames(video_path: str, output_folder: str) -> Tuple[str, str]:
    """
    Extract only the first and last frames from a video.
    
    This is more efficient than extracting all frames when only
    boundary frames are needed for cross-video interpolation.
    
    Args:
        video_path: Path to input video file
        output_folder: Directory to save extracted frames
    
    Returns:
        Tuple of (first_frame_path, last_frame_path)
    
    Raises:
        FileNotFoundError: If video_path doesn't exist
        RuntimeError: If FFmpeg extraction fails
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    
    os.makedirs(output_folder, exist_ok=True)
    
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    first_frame = os.path.join(output_folder, f"{video_name}_first.png")
    last_frame = os.path.join(output_folder, f"{video_name}_last.png")
    
    # Extract first frame
    cmd_first = [
        FFMPEG, "-y",
        "-i", video_path,
        "-vframes", "1",
        "-q:v", "1",
        first_frame
    ]
    
    result = subprocess.run(cmd_first, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"First frame extraction failed: {result.stderr}")
    
    # Get total frame count using ffprobe
    cmd_count = [
        FFMPEG.replace("ffmpeg", "ffprobe"),
        "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=nb_read_frames",
        "-of", "csv=p=0",
        video_path
    ]
    
    # Alternative: use ffmpeg to seek to end and extract last frame
    # Using -sseof to seek from end of file
    cmd_last = [
        FFMPEG, "-y",
        "-sseof", "-0.1",  # Seek 0.1 seconds from end
        "-i", video_path,
        "-update", "1",
        "-q:v", "1",
        last_frame
    ]
    
    result = subprocess.run(cmd_last, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Last frame extraction failed: {result.stderr}")
    
    print(f"[INFO] Extracted first/last frames from: {os.path.basename(video_path)}")
    
    return first_frame, last_frame


def interpolate_between_frames(
    frame1_path: str,
    frame2_path: str,
    output_folder: str,
    config: InterpolatorConfig,
    prefix: str = "transition"
) -> List[str]:
    """
    Interpolate frames between two specific images.
    
    Creates intermediate frames between frame1 and frame2 using FILM.
    
    Args:
        frame1_path: Path to first frame (starting point)
        frame2_path: Path to second frame (ending point)
        output_folder: Directory to save interpolated frames
        config: InterpolatorConfig with interpolation parameters
        prefix: Prefix for output frame filenames
    
    Returns:
        List of paths to all generated frames (including originals)
    """
    os.makedirs(output_folder, exist_ok=True)
    
    # Get interpolator instance
    interpolator = get_interpolator(
        model_path=config.model_path,
        align=config.align,
        block_shape=config.block_shape
    )
    
    # Load the two frames
    frame1 = film_util.read_image(frame1_path)
    frame2 = film_util.read_image(frame2_path)
    
    frames_in_memory = [frame1, frame2]
    
    # Generate interpolated frames
    interpolated_frames = list(film_util.interpolate_recursively_from_memory(
        frames_in_memory,
        config.times_to_interpolate,
        interpolator
    ))
    
    # Save frames
    output_paths = []
    for idx, frame in enumerate(interpolated_frames):
        output_path = os.path.join(output_folder, f"{prefix}_{idx:05d}.png")
        
        # Apply post-processing to interpolated frames (not first/last)
        if config.enable_post_processing and 0 < idx < len(interpolated_frames) - 1:
            frame = post_process_frame(frame, config)
        
        film_util.write_image(output_path, frame)
        output_paths.append(output_path)
    
    # Clear memory after interpolation if configured
    if config.clear_memory_between_transitions:
        # Delete large arrays to free memory
        del frame1, frame2, frames_in_memory, interpolated_frames
        gc.collect()
    
    print(f"[INFO] Generated {len(output_paths)} transition frames")
    
    return output_paths


def concatenate_videos_with_transitions(
    video_paths: List[str],
    transition_folders: List[str],
    output_video: str,
    config: InterpolatorConfig
) -> str:
    """
    Concatenate multiple videos with transition frames between them.
    
    Creates a single video by:
    1. Taking each original video
    2. Adding interpolated transition frames between consecutive videos
    3. Merging everything into one seamless output
    
    Args:
        video_paths: List of input video paths in order
        transition_folders: List of folders containing transition frames
                           (should be len(video_paths) - 1)
        output_video: Path for final concatenated video
        config: InterpolatorConfig with encoding parameters
    
    Returns:
        Path to the created video file
    """
    if len(transition_folders) != len(video_paths) - 1:
        raise ValueError(
            f"Expected {len(video_paths) - 1} transition folders, "
            f"got {len(transition_folders)}"
        )
    
    os.makedirs(os.path.dirname(output_video), exist_ok=True)
    
    # Create a temporary file list for FFmpeg concat
    temp_dir = os.path.join(os.path.dirname(output_video), "_temp_concat")
    os.makedirs(temp_dir, exist_ok=True)
    
    concat_list_path = os.path.join(temp_dir, "concat_list.txt")
    intermediate_videos = []
    
    try:
        # Process each segment
        for i, video_path in enumerate(video_paths):
            # Add the original video
            intermediate_videos.append(video_path)
            
            # Add transition video (if not the last video)
            if i < len(transition_folders):
                transition_folder = transition_folders[i]
                transition_video = os.path.join(temp_dir, f"transition_{i:03d}.mp4")
                
                # Encode transition frames to video (skip first and last frame 
                # as they duplicate the video's last/first frames)
                transition_frames = natsorted(glob.glob(
                    os.path.join(transition_folder, "*.png")
                ))
                
                if len(transition_frames) > 2:
                    # Skip first and last (they're duplicates of video frames)
                    middle_frames = transition_frames[1:-1]
                    
                    # Create temporary folder with renamed frames
                    temp_frames_dir = os.path.join(temp_dir, f"frames_{i:03d}")
                    os.makedirs(temp_frames_dir, exist_ok=True)
                    
                    for idx, frame_path in enumerate(middle_frames):
                        dest = os.path.join(temp_frames_dir, f"frame_{idx:05d}.png")
                        shutil.copy(frame_path, dest)
                    
                    # Encode transition frames
                    cmd = [
                        FFMPEG, "-y",
                        "-framerate", str(config.output_fps),
                        "-i", os.path.join(temp_frames_dir, "frame_%05d.png"),
                        "-c:v", "libx264",
                        "-preset", "slow",
                        "-crf", str(config.video_quality_crf),
                        "-pix_fmt", "yuv420p",
                        transition_video
                    ]
                    
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    if result.returncode == 0:
                        intermediate_videos.append(transition_video)
                    else:
                        print(f"[WARNING] Failed to encode transition {i}: {result.stderr}")
        
        # Write concat list
        with open(concat_list_path, 'w') as f:
            for video in intermediate_videos:
                # Escape single quotes in path
                escaped_path = video.replace("'", "'\\''")
                f.write(f"file '{escaped_path}'\n")
        
        # Concatenate all videos
        cmd = [
            FFMPEG, "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", concat_list_path,
            "-c:v", "libx264",
            "-preset", "slow",
            "-crf", str(config.video_quality_crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_video
        ]
        
        print(f"[INFO] Concatenating {len(intermediate_videos)} segments...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"Video concatenation failed: {result.stderr}")
        
        file_size = os.path.getsize(output_video) / (1024 * 1024)
        print(f"[INFO] Created final video: {output_video} ({file_size:.1f} MB)")
        
        return output_video
        
    finally:
        # Cleanup temp files
        if not config.keep_temp_frames:
            shutil.rmtree(temp_dir, ignore_errors=True)


def process_videos_with_cross_interpolation(
    config: Optional[InterpolatorConfig] = None
) -> dict:
    """
    Process videos with interpolation BETWEEN consecutive videos.
    
    This function:
    1. Extracts only first/last frames from each video (efficient)
    2. Interpolates between last frame of video N and first frame of video N+1
    3. Saves interpolated frames to 'interpolated_frames' folder
    4. Concatenates all videos with transitions into single output
    
    WORKFLOW DIAGRAM:
    -----------------
    
    Input Videos:
        front_1.mp4    front_2.mp4    front_3.mp4
           |              |              |
        [last]─────────[first]          |
                  ↓                     |
            transition_1_2             |
                                       |
                     [last]────────[first]
                              ↓
                        transition_2_3
    
    Output:
        front_x.mp4 = front_1 + transition_1_2 + front_2 + transition_2_3 + front_3
    
    Args:
        config: InterpolatorConfig with processing parameters
    
    Returns:
        Dictionary with processing results for each category
    """
    config = config or InterpolatorConfig()
    
    # ─────────────────────────────────────────────────────────────────────────
    # SET UP OUTPUT DIRECTORIES
    # ─────────────────────────────────────────────────────────────────────────
    interpolated_frames_dir = os.path.join(PROJECT_ROOT, "interpolated_frames")
    for subdir in ["front", "back"]:
        os.makedirs(os.path.join(interpolated_frames_dir, subdir), exist_ok=True)
        os.makedirs(os.path.join(config.output_dir, subdir), exist_ok=True)
    
    # ─────────────────────────────────────────────────────────────────────────
    # FIND INPUT VIDEOS
    # ─────────────────────────────────────────────────────────────────────────
    front_videos = get_video_files(os.path.join(config.input_dir, "front"))
    back_videos = get_video_files(os.path.join(config.input_dir, "back"))
    
    if not front_videos and not back_videos:
        print("[WARNING] No videos found in front/ or back/ subdirectories")
        return {}
    
    # ─────────────────────────────────────────────────────────────────────────
    # PRINT SUMMARY
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CROSS-VIDEO INTERPOLATION PIPELINE")
    print("=" * 70)
    print(f"Input directory:              {config.input_dir}")
    print(f"Interpolated frames output:   {interpolated_frames_dir}")
    print(f"Final video output:           {config.output_dir}")
    print(f"Front videos:                 {len(front_videos)}")
    print(f"Back videos:                  {len(back_videos)}")
    print(f"Times to interpolate:         {config.times_to_interpolate}")
    print(f"Frames per transition:        {2 ** config.times_to_interpolate + 1}")
    print("=" * 70)
    
    results = {}
    
    # ─────────────────────────────────────────────────────────────────────────
    # PROCESS EACH CATEGORY
    # ─────────────────────────────────────────────────────────────────────────
    for category, videos in [("front", front_videos), ("back", back_videos)]:
        if len(videos) < 2:
            print(f"[INFO] Skipping {category}: need at least 2 videos for cross-interpolation")
            continue
        
        print(f"\n{'=' * 70}")
        print(f"Processing {category.upper()} videos ({len(videos)} files)")
        print(f"{'=' * 70}")
        
        category_frames_dir = os.path.join(interpolated_frames_dir, category)
        boundary_frames_dir = os.path.join(category_frames_dir, "boundary_frames")
        os.makedirs(boundary_frames_dir, exist_ok=True)
        
        transition_folders = []
        
        # ─────────────────────────────────────────────────────────────────────
        # STEP 1: Extract first/last frames from all videos
        # ─────────────────────────────────────────────────────────────────────
        print("\n[STEP 1] Extracting boundary frames from all videos...")
        
        boundary_frames = {}  # video_path -> (first_frame, last_frame)
        for video_path in videos:
            first_frame, last_frame = extract_first_last_frames(
                video_path, boundary_frames_dir
            )
            boundary_frames[video_path] = (first_frame, last_frame)
        
        # ─────────────────────────────────────────────────────────────────────
        # STEP 2: Interpolate between consecutive videos
        # ─────────────────────────────────────────────────────────────────────
        print("\n[STEP 2] Interpolating between consecutive videos...")
        
        for i in range(len(videos) - 1):
            video1 = videos[i]
            video2 = videos[i + 1]
            
            video1_name = os.path.splitext(os.path.basename(video1))[0]
            video2_name = os.path.splitext(os.path.basename(video2))[0]
            
            print(f"\n  [{i+1}/{len(videos)-1}] {video1_name} → {video2_name}")
            
            # Get last frame of video1 and first frame of video2
            _, last_frame = boundary_frames[video1]
            first_frame, _ = boundary_frames[video2]
            
            # Create transition folder
            transition_folder = os.path.join(
                category_frames_dir,
                f"transition_{video1_name}_to_{video2_name}"
            )
            
            # Interpolate
            interpolate_between_frames(
                last_frame,
                first_frame,
                transition_folder,
                config,
                prefix="frame"
            )
            
            transition_folders.append(transition_folder)
            
            # Clear GPU memory between transitions to prevent accumulation
            if config.clear_memory_between_transitions:
                clear_gpu_memory()
        
        # ─────────────────────────────────────────────────────────────────────
        # STEP 3: Concatenate all videos with transitions
        # ─────────────────────────────────────────────────────────────────────
        print("\n[STEP 3] Creating final concatenated video...")
        
        output_video = os.path.join(config.output_dir, category, f"{category}_x.mp4")
        
        concatenate_videos_with_transitions(
            videos,
            transition_folders,
            output_video,
            config
        )
        
        results[category] = {
            "input_videos": len(videos),
            "transitions_created": len(transition_folders),
            "output_video": output_video,
            "interpolated_frames_dir": category_frames_dir,
            "status": "success"
        }
    
    # ─────────────────────────────────────────────────────────────────────────
    # FINAL SUMMARY
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CROSS-VIDEO INTERPOLATION COMPLETE")
    print("=" * 70)
    
    for category, result in results.items():
        if result.get("status") == "success":
            print(f"\n{category.upper()}:")
            print(f"  Input videos:      {result['input_videos']}")
            print(f"  Transitions:       {result['transitions_created']}")
            print(f"  Output video:      {result['output_video']}")
            print(f"  Frames saved in:   {result['interpolated_frames_dir']}")
    
    print("\n" + "=" * 70)
    
    return results


# ================================================================================
# MAIN EXECUTION
# ================================================================================

if __name__ == "__main__":
    """
    Standalone execution for the LoopingView project.
    
    Processes videos from outputs/moveless_videos/front and back directories
    with configurations optimized for the dual-camera 360° video setup.
    
    WORKFLOW:
    ---------
    1. Extracts first/last frames from each video (efficient)
    2. Interpolates between last frame of video N and first frame of video N+1
    3. Saves interpolated frames to interpolated_frames/
    4. Concatenates all videos with transitions into front_x.mp4 / back_x.mp4
    
    USAGE:
    ------
    Run directly:
        python interpolate.py
    
    Or import and configure:
        from interpolate import process_videos_with_cross_interpolation, InterpolatorConfig
        
        config = InterpolatorConfig(
            times_to_interpolate=3,  # More frames per transition
            video_quality_crf=18
        )
        process_videos_with_cross_interpolation(config)
    """
    
    # ─────────────────────────────────────────────────────────────────────────
    # CONFIGURE GPU WITH MEMORY LIMIT
    # ─────────────────────────────────────────────────────────────────────────
    # Adjust this based on your GPU memory:
    # - 8GB GPU: use 4096-6144 MB
    # - 6GB GPU: use 3072-4096 MB  
    # - 4GB GPU: use 2048-3072 MB
    # - Set to 0 for no limit (may crash WSL)
    GPU_MEMORY_LIMIT = 4096  # MB - adjust based on your GPU!
    
    configure_gpu(memory_limit_mb=GPU_MEMORY_LIMIT)
    
    # ─────────────────────────────────────────────────────────────────────────
    # ENSURE MODEL EXISTS (download if needed)
    # ─────────────────────────────────────────────────────────────────────────
    if not ensure_model_exists(DEFAULT_MODEL_PATH):
        print("[ERROR] FILM model not available. Exiting.")
        sys.exit(1)
    
    # ─────────────────────────────────────────────────────────────────────────
    # CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
    config = InterpolatorConfig(
        # Input/Output paths
        input_dir="outputs/moveless_videos",
        output_dir="outputs/interpolated_videos",
        model_path=DEFAULT_MODEL_PATH,
        
        # Interpolation settings
        # For cross-video: this determines frames between consecutive videos
        # 2 -> 3 intermediate frames, 3 -> 7 frames, 4 -> 15 frames
        times_to_interpolate=2,
        align=64,
        block_shape=[1, 1],
        
        # Video encoding
        output_fps=30,
        video_quality_crf=18,
        
        # Post-processing
        enable_post_processing=True,
        denoise_strength=5,
        bilateral_d=9,
        bilateral_sigma=75,
        sharpen_amount=1.5,
        sharpen_sigma=1.5,
        
        # GPU Memory Management (important for WSL stability!)
        gpu_memory_limit_mb=GPU_MEMORY_LIMIT,
        clear_memory_between_transitions=True,  # Clears GPU memory after each transition
        
        # Debug
        keep_temp_frames=True,  # Keep interpolated frames
        verbose=True,
    )
    
    # ─────────────────────────────────────────────────────────────────────────
    # RUN CROSS-VIDEO INTERPOLATION
    # ─────────────────────────────────────────────────────────────────────────
    # This creates smooth transitions between consecutive videos and
    # concatenates everything into front_x.mp4 and back_x.mp4
    process_videos_with_cross_interpolation(config)
