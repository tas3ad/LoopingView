"""
FILM Frame Interpolation Pipeline - Batch Video Processing
===========================================================

This module provides a complete pipeline for video frame interpolation using
Google's FILM (Frame Interpolation for Large Motion) model. It processes
multiple video clips, generates smooth interpolated transitions between them,
and merges everything into high-quality output videos.

OVERVIEW
--------
The pipeline performs two main tasks:
1. Creates "original" merged videos (simple concatenation, no interpolation)
2. Creates "interpolated" merged videos (with FILM-generated transition frames)

WORKFLOW
--------
1. Read all videos from outputs/moveless_videos/{folder_name}/
   (e.g., back_1.mp4, back_2.mp4, ...)
2. Extract frames from each video as high-quality PNG images
3. Interpolate frames between consecutive video clips using FILM model
4. Apply optional post-processing (denoise, sharpen) to interpolated frames
5. Optionally duplicate frames for slower gap transitions
6. Merge all frames into a single high-quality output video
7. Save to outputs/interpolated_videos/{folder_name}_interpolated.mp4

OUTPUT FILES
------------
- outputs/interpolated_videos/original_front.mp4  : Concatenated front videos (no interpolation)
- outputs/interpolated_videos/original_back.mp4   : Concatenated back videos (no interpolation)
- outputs/interpolated_videos/front_interpolated.mp4 : Front videos with FILM interpolation
- outputs/interpolated_videos/back_interpolated.mp4  : Back videos with FILM interpolation

USAGE
-----
As standalone script:
    python film_interpolate.py

As module (from main.py):
    from film_interpolate import (
        FilmInterpolatorConfig,
        process_folder,
        create_original_videos,
        ensure_model_exists,
    )
    
    # Create original merged videos
    create_original_videos()
    
    # Create interpolated videos
    config = FilmInterpolatorConfig(folder_name="front", times_to_interpolate=5)
    process_folder(config)

CONFIGURATION
-------------
Key parameters in FilmInterpolatorConfig:

    times_to_interpolate (int): Recursion depth for frame generation
        Formula: frames_per_gap = 2^n + 1
        - 2 → 5 frames   (~0.08s at 60fps)
        - 3 → 9 frames   (~0.15s at 60fps)
        - 4 → 17 frames  (~0.28s at 60fps)
        - 5 → 33 frames  (~0.55s at 60fps)
        - 6 → 65 frames  (~1.08s at 60fps)
    
    duplicate_frames (int): Extra frames to add by duplicating existing ones
        Slows down gap transitions without generating new interpolated content
        Example: 33 FILM frames + 12 duplicates = 45 total gap frames
    
    output_fps (int): Target frame rate (default: 60)
        Higher FPS = faster playback
    
    video_quality_crf (int): H.264 quality (0-51, lower=better, default: 18)
        18 is visually lossless

CURRENT DEFAULTS PER FOLDER
---------------------------
    Front videos:
        - times_to_interpolate: 5 (33 frames per gap)
        - duplicate_frames: 11 (total ~44 gap frames)
    
    Back videos:
        - times_to_interpolate: 6 (65 frames per gap)
        - duplicate_frames: 2 (total ~67 gap frames)

DEPENDENCIES
------------
    - tensorflow: For running the FILM model
    - opencv-python (cv2): For image processing and post-processing
    - imageio-ffmpeg: For video encoding/decoding
    - gdown: For automatic model download from Google Drive
    - natsort: For natural sorting of video files
    - numpy: For array operations

MODEL DOWNLOAD
--------------
The FILM pretrained model is automatically downloaded from Google Drive
on first run if not found at: FILM/pretrained_models/film_net/Style/saved_model/

Manual download URL: https://drive.google.com/drive/folders/1q8110-qp225asX3DQvZnfLfJPkCHmDpy

TECHNICAL NOTES
---------------
- The FILM model is loaded once and reused for all interpolations (singleton pattern)
- Frame extraction uses scale=960:-2 for optimal FILM processing
- Video encoding uses minterpolate filter for additional smoothing
- Post-processing includes denoising, bilateral filtering, and sharpening
- Frame duplication uses equal spacing algorithm for smooth slow-down effect

Author: Taha Ass'ad
Module: film_interpolate.py
Project: LoopingView
"""

import os
import cv2
import subprocess
import glob
import sys
import shutil
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List

import tensorflow as tf
import imageio_ffmpeg
import gdown

# Base path is LoopingView (parent of src)
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILM_DIR = os.path.join(BASE_PATH, "FILM")

# Add the FILM directory to path for imports
sys.path.insert(0, FILM_DIR)

from natsort import natsorted
import numpy as np

# Import FILM modules directly (bypasses Apache Beam CLI issues)
from eval import interpolator as interpolator_lib  # type: ignore[import-not-found]
from eval import util as film_util  # type: ignore[import-not-found]

# ---------- CONFIGURATION ----------
print(f"[INFO] Base path set to: {BASE_PATH}")

# Default paths
DEFAULT_INPUT_DIR = os.path.join(BASE_PATH, "outputs", "moveless_videos")
DEFAULT_OUTPUT_DIR = os.path.join(BASE_PATH, "outputs", "interpolated_videos")
DEFAULT_WORKDIR = os.path.join(DEFAULT_OUTPUT_DIR, "_temp")
DEFAULT_MODEL_PATH = os.path.join(FILM_DIR, "pretrained_models", "film_net", "Style", "saved_model")

# Google Drive URL for downloading pretrained models
GDRIVE_MODEL_URL = "https://drive.google.com/drive/folders/1q8110-qp225asX3DQvZnfLfJPkCHmDpy"

# Tools
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Default quality settings
DEFAULT_TIMES_TO_INTERPOLATE = 4  # 2^4+1 = 17 frames per gap
DEFAULT_ALIGN = 64                # Alignment for optimal model performance
DEFAULT_BLOCK_HEIGHT = 1          # Patch processing (1 = no patching)
DEFAULT_BLOCK_WIDTH = 1           # Patch processing (1 = no patching)
DEFAULT_OUTPUT_FPS = 60           # Output video framerate
DEFAULT_VIDEO_QUALITY_CRF = 18    # Lower = better quality (18 is visually lossless)

# Global interpolator instance (loaded once, reused)
_interpolator = None


# ================================================================================
# CONFIGURATION CLASS
# ================================================================================

@dataclass
class FilmInterpolatorConfig:
    """
    Configuration for FILM frame interpolation processing.
    
    PARAMETER GROUPS:
    -----------------
    
    1. INPUT/OUTPUT PATHS:
       - input_dir: Directory containing source videos
       - output_dir: Directory for interpolated output videos
       - model_path: Path to FILM pretrained model
    
    2. INTERPOLATION PARAMETERS:
       - times_to_interpolate: Recursion depth (higher = more frames)
         Formula: new_frames_per_pair = 2^n + 1
         - 2 → 5 frames
         - 3 → 9 frames
         - 4 → 17 frames
         - 5 → 33 frames
         - 6 → 65 frames
       
       - align: Frame dimension alignment (64 is optimal for FILM)
       - block_shape: [height, width] for patch processing
       
       - duplicate_frames: Number of extra frames to add per gap by duplicating
         existing interpolated frames with equal spacing. This slows down the
         gap transition without generating new interpolated content.
         Example: 33 frames + 15 duplicates = 48 total gap frames
    
    3. VIDEO ENCODING:
       - output_fps: Target frame rate for output video
       - video_quality_crf: H.264 CRF value (0-51, lower=better)
    
    4. PROCESSING OPTIONS:
       - folder_name: Which folder to process ('front' or 'back')
       - enable_post_processing: Apply quality enhancements
    
    GAP SPEED CONTROL:
    ------------------
    The speed of interpolated gaps depends on:
    1. times_to_interpolate: More frames = smoother & slower transition
    2. duplicate_frames: Extra duplicated frames = even slower playback
    3. output_fps: Higher FPS = faster playback
    
    Current defaults per folder:
    - front: times_to_interpolate=5 (33 frames), duplicate_frames=12
    - back:  times_to_interpolate=6 (65 frames), duplicate_frames=3
    """
    
    # Input/Output paths
    input_dir: str = DEFAULT_INPUT_DIR
    output_dir: str = DEFAULT_OUTPUT_DIR
    model_path: str = DEFAULT_MODEL_PATH
    
    # Which folder to process
    folder_name: str = "front"  # 'front' or 'back'
    
    # Interpolation parameters
    times_to_interpolate: int = DEFAULT_TIMES_TO_INTERPOLATE
    align: int = DEFAULT_ALIGN
    block_shape: List[int] = field(default_factory=lambda: [DEFAULT_BLOCK_HEIGHT, DEFAULT_BLOCK_WIDTH])
    
    # Video encoding parameters
    output_fps: int = DEFAULT_OUTPUT_FPS
    video_quality_crf: int = DEFAULT_VIDEO_QUALITY_CRF
    
    # Post-processing
    enable_post_processing: bool = True
    denoise_strength: int = 5
    bilateral_d: int = 9
    bilateral_sigma: float = 75
    sharpen_amount: float = 1.5
    sharpen_sigma: float = 1.5
    
    # Frame duplication for slower gaps (extra frames inserted with equal spacing)
    duplicate_frames: int = 0  # Number of frames to duplicate in each gap
    
    @property
    def workdir(self) -> str:
        """Working directory for temporary files (per folder: _temp/front or _temp/back)."""
        return os.path.join(self.output_dir, "_temp", self.folder_name)
    
    @property
    def input_folder(self) -> str:
        """Full path to input folder."""
        return os.path.join(self.input_dir, self.folder_name)
    
    @property
    def output_video(self) -> str:
        """Full path to output video."""
        return os.path.join(self.output_dir, f"{self.folder_name}_interpolated.mp4")


# ================================================================================
# MODEL DOWNLOAD
# ================================================================================

def ensure_model_exists(model_path: str = DEFAULT_MODEL_PATH) -> bool:
    """
    Ensure FILM model files exist, downloading them if necessary.
    
    Checks for required model files and automatically downloads from
    Google Drive if they are missing.
    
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
        print("[INFO] FILM model found.")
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


def clear_workdir(config: FilmInterpolatorConfig):
    """Clear the working directory for fresh processing."""
    workdir = config.workdir
    if os.path.exists(workdir):
        print(f"[INFO] Clearing work directory: {workdir}")
        shutil.rmtree(workdir)
    os.makedirs(workdir, exist_ok=True)


def get_sorted_videos(input_folder):
    """
    Get all video files from a folder, sorted by their numeric suffix.
    
    Uses natural sorting to handle numeric ordering correctly (e.g., 1, 2, 10
    instead of 1, 10, 2). First tries to match the folder naming pattern,
    then falls back to any .mp4 files.
    
    Args:
        input_folder: Path to folder containing video files
                      (e.g., 'outputs/moveless_videos/front')
    
    Returns:
        List of video file paths, naturally sorted by filename.
        Empty list if no videos found.
    
    Expected naming convention:
        {folder_name}_{number}.mp4
        Examples: front_1.mp4, front_2.mp4, back_1.mp4, back_10.mp4
    
    Example:
        >>> get_sorted_videos('outputs/moveless_videos/front')
        ['front_1.mp4', 'front_2.mp4', 'front_3.mp4', ...]
    """
    folder_name = os.path.basename(input_folder)
    pattern = os.path.join(input_folder, f"{folder_name}_*.mp4")
    videos = glob.glob(pattern)
    
    if not videos:
        # Fallback: try to get any mp4 files
        pattern = os.path.join(input_folder, "*.mp4")
        videos = glob.glob(pattern)
    
    # Natural sort to handle numeric ordering correctly
    return natsorted(videos)


def extract_frames(video_path, output_folder):
    """
    Extract all frames from a video as high-quality PNG images.
    
    Uses FFmpeg with highest quality settings for lossless frame extraction.
    Frames are scaled to 960 pixels width (height auto-calculated to maintain
    aspect ratio) for optimal FILM model processing.
    
    Args:
        video_path: Path to input video file
        output_folder: Directory to save extracted frames
    
    Returns:
        int: Number of frames extracted
    
    Output format:
        {output_folder}/frame_00001.png, frame_00002.png, ...
    
    Technical details:
        - Uses -vsync vfr for variable frame rate handling
        - Quality: -q:v 1 (highest PNG quality)
        - Scale: 960:-2 (width=960, height auto with even number)
    
    Raises:
        subprocess.CalledProcessError: If FFmpeg extraction fails
    """
    os.makedirs(output_folder, exist_ok=True)
    
    # Clear existing frames
    for f in glob.glob(f"{output_folder}/frame_*.png"):
        os.remove(f)
    
    cmd = [
        FFMPEG, "-i", video_path,
        "-vsync", "vfr",
        "-q:v", "1",  # Highest quality for PNG extraction
        "-vf", "scale=960:-2",
        f"{output_folder}/frame_%05d.png"
    ]
    print(f"[INFO] Extracting frames from: {os.path.basename(video_path)}")
    subprocess.run(cmd, check=True, capture_output=True)
    
    frame_count = len(glob.glob(f"{output_folder}/frame_*.png"))
    print(f"[INFO] Extracted {frame_count} frames to {output_folder}")
    return frame_count


def get_last_frame(folder):
    """
    Get the last frame (by natural sort order) from a folder of extracted frames.
    
    Args:
        folder: Path to folder containing frame_*.png files
    
    Returns:
        str: Path to the last frame, or None if no frames found
    
    Example:
        >>> get_last_frame('_temp/video_001_frames')
        '_temp/video_001_frames/frame_00045.png'
    """
    frames = natsorted(glob.glob(f"{folder}/frame_*.png"))
    return frames[-1] if frames else None


def get_first_frame(folder):
    """
    Get the first frame (by natural sort order) from a folder of extracted frames.
    
    Args:
        folder: Path to folder containing frame_*.png files
    
    Returns:
        str: Path to the first frame, or None if no frames found
    
    Example:
        >>> get_first_frame('_temp/video_001_frames')
        '_temp/video_001_frames/frame_00001.png'
    """
    frames = natsorted(glob.glob(f"{folder}/frame_*.png"))
    return frames[0] if frames else None


def get_interpolator(config: FilmInterpolatorConfig):
    """
    Get or create the FILM interpolator instance (singleton pattern).
    
    Loads the FILM model once and reuses it for all subsequent interpolations.
    This significantly improves performance when processing multiple gaps.
    
    Args:
        config: FilmInterpolatorConfig with model_path, align, and block_shape
    
    Returns:
        interpolator_lib.Interpolator: Loaded FILM model instance
    
    Notes:
        - First call loads the model (may take several seconds)
        - Subsequent calls return the cached instance
        - Model is stored in global _interpolator variable
    
    Technical parameters:
        - align: Frame dimension alignment (64 optimal for FILM)
        - block_shape: Patch processing shape [height, width]
          [1, 1] means no patching (process full frame)
    """
    global _interpolator
    if _interpolator is None:
        print("[INFO] Loading FILM model (this may take a moment)...")
        _interpolator = interpolator_lib.Interpolator(
            config.model_path, 
            align=config.align,
            block_shape=config.block_shape
        )
        print("[INFO] FILM model loaded successfully!")
    return _interpolator


def interpolate_gap(frame1_path, frame2_path, out_folder, gap_index, config: FilmInterpolatorConfig):
    """
    Interpolate frames between two input frames using the FILM model directly.
    This bypasses the Apache Beam CLI to avoid timeout issues.
    
    Args:
        frame1_path: Path to the first frame image
        frame2_path: Path to the second frame image
        out_folder: Directory to save output frames
        gap_index: Index of this gap (for naming)
        config: FilmInterpolatorConfig with interpolation parameters
    
    Returns:
        Path to the gap directory containing interpolated frames
    """

    gap_dir = os.path.join(out_folder, f"gap_{gap_index:03d}")
    interp_dir = os.path.join(gap_dir, "interpolated_frames")
    os.makedirs(interp_dir, exist_ok=True)

    # Copy input images to gap directory for reference
    inp1 = os.path.join(gap_dir, "00001.png")
    inp2 = os.path.join(gap_dir, "00002.png")
    shutil.copy(frame1_path, inp1)
    shutil.copy(frame2_path, inp2)
    
    print(f"[INFO] Interpolating gap {gap_index} between clips...")
    print(f"[INFO] Using times_to_interpolate={config.times_to_interpolate} (generates {2**config.times_to_interpolate + 1} frames)")
    
    # Get the interpolator
    interpolator = get_interpolator(config)
    
    # Read input frames
    frame1 = film_util.read_image(frame1_path)
    frame2 = film_util.read_image(frame2_path)
    
    # Generate interpolated frames using recursive interpolation
    frames_list = list(film_util.interpolate_recursively_from_memory(
        [frame1, frame2], 
        config.times_to_interpolate, 
        interpolator
    ))
    
    # Save all frames to output directory
    print(f"[INFO] Saving {len(frames_list)} frames to {interp_dir}")
    for idx, frame in enumerate(frames_list):
        output_path = os.path.join(interp_dir, f"frame_{idx:03d}.png")
        film_util.write_image(output_path, frame)
    
    print(f"[INFO] Generated {len(frames_list)} interpolated frames for gap {gap_index}")
    
    # Post-process interpolated frames for quality (AFTER all frames saved)
    if config.enable_post_processing:
        print("[INFO] Post-processing interpolated frames...")
        interp_frames = natsorted(glob.glob(f"{interp_dir}/frame_*.png"))

        for frame_path in interp_frames[1:-1]:  # Skip first/last (inputs)
            img = cv2.imread(frame_path)
            if img is None:
                continue

            # Denoise
            denoised = cv2.fastNlMeansDenoisingColored(
                img, None, 
                config.denoise_strength, config.denoise_strength, 7, 21
            )
            
            # Bilateral smooth
            smooth = cv2.bilateralFilter(
                denoised, config.bilateral_d, 
                config.bilateral_sigma, config.bilateral_sigma
            )
            
            # Sharpen
            gaussian = cv2.GaussianBlur(smooth, (0, 0), config.sharpen_sigma)
            sharpened = cv2.addWeighted(
                smooth, config.sharpen_amount, 
                gaussian, -(config.sharpen_amount - 1.0), 0
            )
            
            sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
            cv2.imwrite(frame_path, sharpened, [cv2.IMWRITE_PNG_COMPRESSION, 0])

        print(f"[INFO] Post-processed {len(interp_frames)-2 if len(interp_frames)>2 else 0} frames for gap {gap_index}")    

    return gap_dir


def duplicate_frames_with_equal_spacing(frames: List[str], num_duplicates: int) -> List[str]:
    """
    Duplicate frames with equal spacing to slow down gap transitions.
    
    This function adds extra frames by duplicating existing ones at evenly
    distributed positions throughout the frame sequence. This creates a
    slow-motion effect without generating new interpolated content.
    
    Args:
        frames: List of frame paths (original interpolated frames)
        num_duplicates: Total number of extra frames to add
    
    Returns:
        List[str]: New list with duplicated frames inserted at equal intervals
    
    Algorithm:
        1. Calculate evenly spaced positions: pos = (i+1) * (n-1) / (duplicates+1)
        2. Round positions to nearest frame index
        3. Count duplicates at each position (may cluster if many duplicates)
        4. Insert duplicates after their source frames
    
    Example:
        With 33 frames and 12 duplicates:
        - Positions calculated at intervals of ~2.5 frames
        - Result: 33 + 12 = 45 total frames
        - Gap duration increases from 0.55s to 0.75s at 60fps
    
    Notes:
        - Returns original list unchanged if num_duplicates <= 0
        - Duplicates may cluster at same position if num_duplicates > len(frames)
    """
    if num_duplicates <= 0 or len(frames) < 2:
        return frames
    
    result = []
    n = len(frames)
    
    # Calculate positions where we should duplicate frames
    # We want to spread duplicates evenly across the gap
    # Using floating point positions for even distribution
    duplicate_positions = []
    for i in range(num_duplicates):
        # Distribute evenly across the frame range (excluding first and last)
        pos = (i + 1) * (n - 1) / (num_duplicates + 1)
        duplicate_positions.append(int(round(pos)))
    
    # Count duplicates at each position
    dup_count = {}
    for pos in duplicate_positions:
        dup_count[pos] = dup_count.get(pos, 0) + 1
    
    # Build result with duplicates
    for i, frame in enumerate(frames):
        result.append(frame)
        # Add duplicates after this frame if needed
        if i in dup_count:
            for _ in range(dup_count[i]):
                result.append(frame)
    
    print(f"[INFO] Frame duplication: {len(frames)} -> {len(result)} frames (+{num_duplicates} duplicates)")
    return result


def collect_all_frames(video_frame_folders, gap_folders, config: FilmInterpolatorConfig):
    """
    Collect all frames in the correct order for final video assembly.
    
    Assembles frames from video clips and interpolated gaps into a single
    ordered sequence ready for video encoding.
    
    Args:
        video_frame_folders: List of folders containing extracted video frames
                            (e.g., ['_temp/video_001_frames', '_temp/video_002_frames'])
        gap_folders: List of folders containing interpolated gap frames
                    (e.g., ['_temp/gap_001', '_temp/gap_002'])
        config: FilmInterpolatorConfig with duplicate_frames setting
    
    Returns:
        List[str]: Ordered list of all frame paths for video encoding
    
    Assembly order:
        video1_all_frames → gap1_middle_frames → video2_frames[1:] → gap2_middle_frames → ...
    
    Frame handling:
        - First video: All frames included
        - Subsequent videos: Skip first frame (duplicate of last gap frame)
        - Gap frames: Skip first and last (duplicates of adjacent video frames)
        - Frame duplication applied to gaps if config.duplicate_frames > 0
    
    Example with 3 videos:
        [v1_f1, v1_f2, ..., v1_fN] + [gap1_f2, ..., gap1_fM-1] + 
        [v2_f2, ..., v2_fN] + [gap2_f2, ..., gap2_fM-1] + [v3_f2, ..., v3_fN]
    """
    all_frames = []
    
    for i, video_folder in enumerate(video_frame_folders):
        # Get frames from this video
        video_frames = natsorted(glob.glob(f"{video_folder}/frame_*.png"))
        
        if i == 0:
            # First video: include all frames
            all_frames.extend(video_frames)
        else:
            # Subsequent videos: skip first frame (it's the same as last interpolated frame)
            all_frames.extend(video_frames[1:] if len(video_frames) > 1 else video_frames)
        
        # Add interpolated frames after this video (except after the last video)
        if i < len(gap_folders):
            gap_dir = gap_folders[i]
            interp_frames = natsorted(glob.glob(f"{gap_dir}/interpolated_frames/*.png"))
            # Skip first and last interpolated frames (duplicates of original frames)
            if len(interp_frames) > 2:
                gap_frames = interp_frames[1:-1]
            elif interp_frames:
                gap_frames = interp_frames
            else:
                gap_frames = []
            
            # Apply frame duplication for slower gaps
            if config.duplicate_frames > 0 and gap_frames:
                gap_frames = duplicate_frames_with_equal_spacing(gap_frames, config.duplicate_frames)
            
            all_frames.extend(gap_frames)
    
    return all_frames


def merge_frames_to_video(frames, output_video, config: FilmInterpolatorConfig):
    """
    Merge all collected frames into a single high-quality video.
    
    Uses FFmpeg with H.264 encoding and motion interpolation filter for
    additional smoothing. Applies Lanczos scaling for high-quality upscaling.
    
    Args:
        frames: List of frame paths in playback order
        output_video: Path for output video file
        config: FilmInterpolatorConfig with fps, crf, and workdir settings
    
    Returns:
        str: Path to created video file
    
    Raises:
        RuntimeError: If FFmpeg encoding fails
    
    FFmpeg pipeline:
        1. Read PNG frames at specified framerate
        2. Apply minterpolate filter (motion-compensated interpolation)
        3. Scale to 1920 width with Lanczos algorithm
        4. Encode with H.264 (libx264), slow preset for quality
        5. Add faststart flag for web streaming compatibility
    
    Quality settings:
        - CRF 18: Visually lossless (default)
        - Preset slow: Better compression, longer encoding
        - Pixel format: yuv420p for compatibility
    
    Technical notes:
        - minterpolate uses MCI (motion-compensated interpolation) mode
        - mc_mode=aobmc (adaptive overlapped block motion compensation)
        - Temporary frames copied with sequential numbering for FFmpeg
    """
    # Create temporary directory for sequential frame numbering
    merged_dir = os.path.join(config.workdir, "merged_frames")
    if os.path.exists(merged_dir):
        shutil.rmtree(merged_dir)
    os.makedirs(merged_dir)
    
    print(f"[INFO] Preparing {len(frames)} frames for video encoding...")
    
    # Copy frames with sequential numbering
    for idx, img in enumerate(frames):
        outname = os.path.join(merged_dir, f"{idx:06d}.png")
        shutil.copy(img, outname)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_video), exist_ok=True)
    
    # High-quality video encoding
    fps = config.output_fps
    crf = config.video_quality_crf
    cmd = [
        FFMPEG, "-y",
        "-framerate", str(fps),
        "-i", f"{merged_dir}/%06d.png",
        "-filter_complex", f"[0:v]minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc[blend];[blend]scale=1920:-2:flags=lanczos[v]",
        "-map", "[v]",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        output_video
    ]
    
    print(f"[INFO] Encoding final video: {output_video}")
    print(f"[INFO] Command: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"[ERROR] Video encoding failed: {result.stderr}")
        raise RuntimeError("FFmpeg video encoding failed")
    
    print(f"[INFO] Video successfully created: {output_video}")
    return output_video


def concatenate_videos(input_folder: str, output_video: str) -> str:
    """
    Concatenate all videos from a folder into a single video file.
    
    Uses FFmpeg's concat demuxer for fast, lossless concatenation without
    re-encoding. Videos must have compatible codecs and parameters.
    
    Args:
        input_folder: Path to folder containing source videos
                      (e.g., 'outputs/moveless_videos/front')
        output_video: Path for output concatenated video
                      (e.g., 'outputs/interpolated_videos/original_front.mp4')
    
    Returns:
        str: Path to created video, or None if failed
    
    Process:
        1. Get sorted list of videos from input folder
        2. Create temporary concat list file for FFmpeg
        3. Run FFmpeg concat demuxer with stream copy (-c copy)
        4. Clean up temporary files
    
    Special cases:
        - Single video: Simply copied to output path
        - No videos: Returns None with warning
    
    Notes:
        - Uses -c copy for lossless, fast concatenation
        - Videos should have same codec, resolution, and framerate
        - Temporary concat list created in _temp_concat subdirectory
    
    Example:
        >>> concatenate_videos('moveless_videos/front', 'output/original_front.mp4')
        'output/original_front.mp4'
    """
    videos = get_sorted_videos(input_folder)
    
    if not videos:
        print(f"[WARNING] No videos found in {input_folder}")
        return None
    
    if len(videos) == 1:
        # Just copy the single video
        os.makedirs(os.path.dirname(output_video), exist_ok=True)
        shutil.copy(videos[0], output_video)
        print(f"[INFO] Single video copied to: {output_video}")
        return output_video
    
    print(f"[INFO] Concatenating {len(videos)} videos from {input_folder}")
    for i, v in enumerate(videos, 1):
        print(f"  {i}. {os.path.basename(v)}")
    
    # Create a temporary file list for ffmpeg concat demuxer
    temp_dir = os.path.join(os.path.dirname(output_video), "_temp_concat")
    os.makedirs(temp_dir, exist_ok=True)
    concat_list = os.path.join(temp_dir, "concat_list.txt")
    
    # Write the concat list file
    with open(concat_list, "w") as f:
        for video in videos:
            # Use absolute paths and escape single quotes
            abs_path = os.path.abspath(video)
            f.write(f"file '{abs_path}'\n")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_video), exist_ok=True)
    
    # Concatenate using ffmpeg concat demuxer
    cmd = [
        FFMPEG, "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", concat_list,
        "-c", "copy",  # Copy streams without re-encoding
        output_video
    ]
    
    print(f"[INFO] Concatenating to: {output_video}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # Cleanup temp files
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    
    if result.returncode != 0:
        print(f"[ERROR] Concatenation failed: {result.stderr}")
        return None
    
    print(f"[INFO] Original video created: {output_video}")
    return output_video


def create_original_videos(input_dir: str = DEFAULT_INPUT_DIR, output_dir: str = DEFAULT_OUTPUT_DIR):
    """
    Create original (non-interpolated) merged videos for front and back folders.
    
    This is a convenience function that concatenates all videos from each
    folder into single output files. No frame interpolation is applied -
    videos are simply joined together with stream copy.
    
    Args:
        input_dir: Base input directory containing front/back subfolders
                   (default: outputs/moveless_videos)
        output_dir: Output directory for merged videos
                   (default: outputs/interpolated_videos)
    
    Returns:
        dict: Results for each folder with structure:
            {
                'front': {'status': 'success', 'output': '...', 'video_count': N},
                'back': {'status': 'skipped', 'reason': 'folder_not_found'}
            }
    
    Output files created:
        - {output_dir}/original_front.mp4 : All front/*.mp4 videos concatenated
        - {output_dir}/original_back.mp4  : All back/*.mp4 videos concatenated
    
    Status values:
        - 'success': Video created successfully
        - 'skipped': Folder not found or no videos
        - 'failed': FFmpeg concatenation failed
    
    Use case:
        Creates reference videos to compare against interpolated versions.
        Useful for evaluating FILM interpolation quality.
    """
    results = {}
    
    for folder_name in ["front", "back"]:
        input_folder = os.path.join(input_dir, folder_name)
        output_video = os.path.join(output_dir, f"original_{folder_name}.mp4")
        
        if not os.path.exists(input_folder):
            print(f"[SKIP] Folder does not exist: {input_folder}")
            results[folder_name] = {"status": "skipped", "reason": "folder_not_found"}
            continue
        
        videos = get_sorted_videos(input_folder)
        if not videos:
            print(f"[SKIP] No videos in {input_folder}")
            results[folder_name] = {"status": "skipped", "reason": "no_videos"}
            continue
        
        print(f"\n{'='*60}")
        print(f"Creating original_{folder_name}.mp4")
        print(f"{'='*60}")
        
        output = concatenate_videos(input_folder, output_video)
        
        if output:
            results[folder_name] = {"status": "success", "output": output, "video_count": len(videos)}
        else:
            results[folder_name] = {"status": "failed"}
    
    return results


def process_folder(config: FilmInterpolatorConfig):
    """
    Main processing function for FILM interpolation of a single folder.
    
    This is the primary entry point for interpolating videos. It processes
    all videos in the specified folder and creates one merged output video
    with smooth interpolated transitions between clips.
    
    Args:
        config: FilmInterpolatorConfig with all processing parameters:
            - folder_name: 'front' or 'back'
            - times_to_interpolate: Recursion depth for FILM (2-6)
            - duplicate_frames: Extra frames for slower gaps
            - output_fps: Target frame rate
            - video_quality_crf: Encoding quality (0-51)
            - enable_post_processing: Apply denoise/sharpen
    
    Returns:
        str: Path to created interpolated video
    
    Processing steps:
        1. Extract frames from all source videos
        2. Interpolate gaps between consecutive videos using FILM
        3. Apply post-processing to interpolated frames (if enabled)
        4. Collect all frames in correct order
        5. Apply frame duplication for slower gaps (if configured)
        6. Encode final video with FFmpeg
    
    Output:
        {output_dir}/{folder_name}_interpolated.mp4
        (e.g., outputs/interpolated_videos/front_interpolated.mp4)
    
    Requirements:
        - At least 2 videos in input folder
        - FILM model must be available (auto-downloaded if missing)
    
    Raises:
        SystemExit: If input folder doesn't exist or has < 2 videos
        RuntimeError: If FFmpeg encoding fails
    
    Example:
        config = FilmInterpolatorConfig(
            folder_name='front',
            times_to_interpolate=5,
            duplicate_frames=12
        )
        output_path = process_folder(config)
    """
    input_folder = config.input_folder
    
    # Validate input folder exists
    if not os.path.exists(input_folder):
        print(f"[ERROR] Input folder does not exist: {input_folder}")
        sys.exit(1)
    
    # Get sorted list of videos
    videos = get_sorted_videos(input_folder)
    
    if len(videos) < 2:
        print(f"[ERROR] Need at least 2 videos for interpolation. Found: {len(videos)}")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"FILM Frame Interpolation Pipeline")
    print(f"{'='*60}")
    print(f"Input folder: {config.folder_name}")
    print(f"Videos found: {len(videos)}")
    for i, v in enumerate(videos, 1):
        print(f"  {i}. {os.path.basename(v)}")
    print(f"Output: {config.output_video}")
    print(f"Quality: times_to_interpolate={config.times_to_interpolate}, CRF={config.video_quality_crf}, FPS={config.output_fps}")
    print(f"{'='*60}\n")
    
    # Ensure output directory exists
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Clear work directory
    clear_workdir(config)
    
    # Step 1: Extract frames from all videos
    print("\n[STEP 1] Extracting frames from all videos...")
    video_frame_folders = []
    for i, video in enumerate(videos, 1):
        frame_folder = os.path.join(config.workdir, f"video_{i:03d}_frames")
        extract_frames(video, frame_folder)
        video_frame_folders.append(frame_folder)
    
    # Step 2: Interpolate gaps between consecutive videos
    print("\n[STEP 2] Interpolating gaps between consecutive videos...")
    gap_folders = []
    for i in range(len(videos) - 1):
        print(f"\n[INFO] Processing gap {i+1}/{len(videos)-1}: "
              f"{os.path.basename(videos[i])} -> {os.path.basename(videos[i+1])}")
        
        # Get transition frames
        last_frame = get_last_frame(video_frame_folders[i])
        first_frame = get_first_frame(video_frame_folders[i + 1])
        
        if not last_frame or not first_frame:
            print(f"[ERROR] Could not find transition frames for gap {i+1}")
            continue
        
        # Interpolate the gap with provided settings
        gap_dir = interpolate_gap(
            last_frame, first_frame, config.workdir, i + 1, config
        )
        gap_folders.append(gap_dir)
    
    # Step 3: Collect all frames in order
    print("\n[STEP 3] Collecting all frames for final video...")
    all_frames = collect_all_frames(video_frame_folders, gap_folders, config)
    print(f"[INFO] Total frames collected: {len(all_frames)}")
    
    # Step 4: Create final merged video
    print("\n[STEP 4] Creating final merged video...")
    merge_frames_to_video(all_frames, config.output_video, config)
    
    print(f"\n{'='*60}")
    print(f"PROCESSING COMPLETE!")
    print(f"{'='*60}")
    print(f"Output video: {config.output_video}")
    print(f"Total frames: {len(all_frames)}")
    print(f"Videos processed: {len(videos)}")
    print(f"Gaps interpolated: {len(gap_folders)}")
    print(f"{'='*60}\n")
    
    return config.output_video


def main():
    """
    Main entry point - processes both front and back folders.
    
    This function orchestrates the complete FILM interpolation pipeline:
    1. Configures TensorFlow GPU memory growth (if GPU available)
    2. Ensures FILM model is downloaded and available
    3. Creates original merged videos (no interpolation)
    4. Creates interpolated videos for front and back folders
    
    Default configurations:
        Front folder:
            - times_to_interpolate: 5 (33 frames per gap)
            - duplicate_frames: 11 (+11 extra frames)
            - Total gap duration: ~0.73s at 60fps
        
        Back folder:
            - times_to_interpolate: 6 (65 frames per gap)
            - duplicate_frames: 2 (+2 extra frames)
            - Total gap duration: ~1.12s at 60fps
    
    Output files:
        - outputs/interpolated_videos/original_front.mp4
        - outputs/interpolated_videos/original_back.mp4
        - outputs/interpolated_videos/front_interpolated.mp4
        - outputs/interpolated_videos/back_interpolated.mp4
    
    GPU Configuration:
        - Enables memory growth to prevent TensorFlow from allocating all GPU memory
        - Falls back to CPU if no GPU detected
    
    Model Download:
        - Automatically downloads FILM model from Google Drive if not found
        - Model saved to: FILM/pretrained_models/film_net/Style/saved_model/
    
    Usage:
        python film_interpolate.py
    
    Notes:
        - Skips folders that don't exist or have fewer than 2 videos
        - Can be imported and called from main.py pipeline
    """
    
    # Configure TensorFlow GPU memory growth
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"[INFO] GPU configured: {len(gpus)} device(s) available")
        except Exception as e:
            print(f"[WARNING] Could not set memory growth: {e}")
    else:
        print("[INFO] No GPU detected, using CPU")

    # Ensure model exists (download if needed)
    if not ensure_model_exists(DEFAULT_MODEL_PATH):
        print("[ERROR] FILM model not available. Exiting.")
        sys.exit(1)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 0: Create original (non-interpolated) merged videos
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n{'#'*70}")
    print("# Creating Original Merged Videos (no interpolation)")
    print(f"{'#'*70}")
    
    original_results = create_original_videos(DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR)
    
    for folder, result in original_results.items():
        if result.get("status") == "success":
            print(f"  ✓ original_{folder}.mp4 ({result.get('video_count', 0)} videos merged)")
        else:
            print(f"  ✗ original_{folder}.mp4: {result.get('status')} - {result.get('reason', '')}")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1: Create interpolated videos
    # ─────────────────────────────────────────────────────────────────────────
    
    # Process both front and back folders
    folders_to_process = ["front", "back"]
    
    for folder_name in folders_to_process:
        # Check if input folder exists before processing
        input_folder = os.path.join(DEFAULT_INPUT_DIR, folder_name)
        if not os.path.exists(input_folder):
            print(f"\n[SKIP] Input folder does not exist: {input_folder}")
            continue
        
        # Check if there are videos to process
        videos = get_sorted_videos(input_folder)
        if len(videos) < 2:
            print(f"\n[SKIP] Need at least 2 videos for interpolation in {folder_name}. Found: {len(videos)}")
            continue
        
        print(f"\n{'#'*70}")
        print(f"# Processing: {folder_name.upper()}")
        print(f"{'#'*70}")
        
        # Different settings for front vs back folders
        if folder_name == "front":
            times_to_interpolate = 5   # 33 frames per gap
            duplicate_frames = 9 + 2     # duplicated frames
        else:  # back
            times_to_interpolate = 6   # 65 frames per gap
            duplicate_frames = 0 + 2      # duplicated frames
        
        config = FilmInterpolatorConfig(
            # Which folder to process
            folder_name=folder_name,
            
            # Input/Output paths (defaults work for LoopingView project)
            input_dir=DEFAULT_INPUT_DIR,
            output_dir=DEFAULT_OUTPUT_DIR,
            model_path=DEFAULT_MODEL_PATH,
            
            # Interpolation settings
            # times_to_interpolate: 2→5 frames, 3→9 frames, 4→17 frames, 5→33 frames, 6→65 frames
            times_to_interpolate=times_to_interpolate, 
            align=64,
            block_shape=[1, 1],
            
            # Frame duplication (for slower gap transitions)
            duplicate_frames=duplicate_frames,
            
            # Video encoding
            output_fps=60,
            video_quality_crf=18,  # Lower = better quality (18 is visually lossless)
            
            # Post-processing
            enable_post_processing=True,
            denoise_strength=5,
            bilateral_d=9,
            bilateral_sigma=75,
            sharpen_amount=1.5,
            sharpen_sigma=1.5,
        )
        
        # Process the folder
        process_folder(config)
    
    print(f"\n{'='*70}")
    print("ALL FOLDERS PROCESSED!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
