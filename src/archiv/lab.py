"""
FILM Frame Interpolation Pipeline - Batch Video Processing
===========================================================
This script processes multiple video clips from a folder and generates
a single merged video with interpolated transitions between each clip.

Usage:
    python lab.py --input_folder back
    python lab.py --input_folder front

The script will:
1. Read all videos from inter_clips/{folder_name}/ (e.g., back_1.mp4, back_2.mp4, ...)
2. Extract frames from each video
3. Interpolate missing frames between consecutive video pairs (using direct model calls)
4. Merge everything into a single high-quality output video
5. Save to interpolated_material/{folder_name}_interpolated.mp4
"""

import os
import cv2
import subprocess
import glob
import sys
import shutil
import argparse
from pathlib import Path

import tensorflow as tf
import imageio_ffmpeg

# Add the FILM directory to path for imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from natsort import natsorted
import numpy as np

# Import FILM modules directly (bypasses Apache Beam CLI issues)
from eval import interpolator as interpolator_lib
from eval import util as film_util

# ---------- CONFIGURATION ----------
# Base paths (WSL format for compatibility)
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) 
print(f"[INFO] Base path set to: {BASE_PATH}")
INPUT_CLIPS_DIR = f"{BASE_PATH}/inter_clips"
OUTPUT_DIR = f"{BASE_PATH}/interpolated_material"
FILM_DIR = f"{BASE_PATH}/FILM/"
WORKDIR = f"{FILM_DIR}/photos/interp_job"
FILM_MODEL_PATH = f"{FILM_DIR}/pretrained_models/film_net/Style/saved_model"

# Tools
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Default quality settings
DEFAULT_TIMES_TO_INTERPOLATE = 4  # Reduced for CPU (2^4+1 = 17 frames per gap, much faster)
DEFAULT_ALIGN = 64                # Alignment for optimal model performance
DEFAULT_BLOCK_HEIGHT = 1          # Patch processing (1 = no patching)
DEFAULT_BLOCK_WIDTH = 1           # Patch processing (1 = no patching)
DEFAULT_OUTPUT_FPS = 60           # Output video framerate
DEFAULT_VIDEO_QUALITY_CRF = 18    # Lower = better quality (18 is visually lossless)

# Global interpolator instance (loaded once, reused)
_interpolator = None


def install_requirements():
    """Install required Python packages if not already installed."""
    requirements_file = f"{FILM_DIR}/requirements.txt"
    print("[INFO] Checking and installing requirements...")
    try:
        subprocess.run(
            ["pip", "install", "-r", requirements_file, "-q"],
            check=True,
            capture_output=True
        )
        print("[INFO] Requirements satisfied.")
    except subprocess.CalledProcessError as e:
        print(f"[WARNING] Could not install requirements: {e}")


def clear_output_folder(folder_path):
    """Clear the output folder before each run."""
    if os.path.exists(folder_path):
        print(f"[INFO] Clearing output folder: {folder_path}")
        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)
            if os.path.isfile(item_path):
                os.remove(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)
    os.makedirs(folder_path, exist_ok=True)


def clear_workdir():
    """Clear the working directory for fresh processing."""
    if os.path.exists(WORKDIR):
        print(f"[INFO] Clearing work directory: {WORKDIR}")
        shutil.rmtree(WORKDIR)
    os.makedirs(WORKDIR, exist_ok=True)


def get_sorted_videos(input_folder):
    """
    Get all video files from a folder, sorted by their numeric suffix.
    Expected naming: {folder_name}_{number}.mp4 (e.g., back_1.mp4, back_2.mp4)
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
    """Extract all frames from a video as high-quality PNG images."""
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
    """Get the last frame from a folder of extracted frames."""
    frames = natsorted(glob.glob(f"{folder}/frame_*.png"))
    return frames[-1] if frames else None


def get_first_frame(folder):
    """Get the first frame from a folder of extracted frames."""
    frames = natsorted(glob.glob(f"{folder}/frame_*.png"))
    return frames[0] if frames else None


def get_interpolator(align=DEFAULT_ALIGN, block_shape=None):
    """
    Get or create the FILM interpolator instance.
    Loads the model once and reuses it for all interpolations.
    """
    global _interpolator
    if _interpolator is None:
        print("[INFO] Loading FILM model (this may take a moment)...")
        block_shape = block_shape or [DEFAULT_BLOCK_HEIGHT, DEFAULT_BLOCK_WIDTH]
        _interpolator = interpolator_lib.Interpolator(
            FILM_MODEL_PATH, 
            align=align,
            block_shape=block_shape
        )
        print("[INFO] FILM model loaded successfully!")
    return _interpolator


def interpolate_gap(frame1_path, frame2_path, out_folder, gap_index, times_to_interpolate=3, output_fps=30):
    """
    Interpolate frames between two input frames using the FILM model directly.
    This bypasses the Apache Beam CLI to avoid timeout issues.
    
    Args:
        frame1_path: Path to the first frame image
        frame2_path: Path to the second frame image
        out_folder: Directory to save output frames
        gap_index: Index of this gap (for naming)
        times_to_interpolate: Number of recursive interpolations (2^n - 1 new frames)
        output_fps: Not used here, kept for API compatibility
    
    Returns:
        Path to the gap directory containing interpolated frames
    """

    gap_dir = os.path.join(out_folder, f"gap_{gap_index:03d}")
    interp_dir = os.path.join(gap_dir, "interpolated_frames")
    os.makedirs(interp_dir, exist_ok=True)

    # Copy input images to gap directory for reference
    inp1 = os.path.join(gap_dir, "00001.png")
    inp2 = os.path.join(gap_dir, "00002.png")
    subprocess.run(["cp", frame1_path, inp1], check=True)
    subprocess.run(["cp", frame2_path, inp2], check=True)
    
    print(f"[INFO] Interpolating gap {gap_index} between clips...")
    print(f"[INFO] Using times_to_interpolate={times_to_interpolate} (generates {2**times_to_interpolate + 1} frames)")
    
    # Get the interpolator
    interpolator = get_interpolator()
    
    # Read input frames
    frame1 = film_util.read_image(frame1_path)
    frame2 = film_util.read_image(frame2_path)
    
    # Generate interpolated frames using recursive interpolation
    frames_list = list(film_util.interpolate_recursively_from_memory(
        [frame1, frame2], 
        times_to_interpolate, 
        interpolator
    ))
    
    # Save all frames to output directory
    print(f"[INFO] Saving {len(frames_list)} frames to {interp_dir}")
    for idx, frame in enumerate(frames_list):
        output_path = os.path.join(interp_dir, f"frame_{idx:03d}.png")
        film_util.write_image(output_path, frame)
    
    print(f"[INFO] Generated {len(frames_list)} interpolated frames for gap {gap_index}")
    
    # Post-process interpolated frames for quality (AFTER all frames saved)
    print("[INFO] Post-processing interpolated frames...")
    interp_frames = natsorted(glob.glob(f"{interp_dir}/frame_*.png"))

    for frame_path in interp_frames[1:-1]:  # Skip first/last (inputs)
        img = cv2.imread(frame_path)
        if img is None:
            continue

        # Denoise
        denoised = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
        
        # Bilateral smooth
        smooth = cv2.bilateralFilter(denoised, 9, 75, 75)
        
        # Sharpen
        gaussian = cv2.GaussianBlur(smooth, (0, 0), 1.5)
        sharpened = cv2.addWeighted(smooth, 1.5, gaussian, -0.5, 0)
        
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        cv2.imwrite(frame_path, sharpened, [cv2.IMWRITE_PNG_COMPRESSION, 0])

    print(f"[INFO] Post-processed {len(interp_frames)-2 if len(interp_frames)>2 else 0} frames for gap {gap_index}")    
        #...........................

    return gap_dir


def collect_all_frames(video_frame_folders, gap_folders):
    """
    Collect all frames in the correct order for final video assembly.
    Order: video1_frames -> gap1_interp -> video2_frames -> gap2_interp -> ...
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
                all_frames.extend(interp_frames[1:-1])
            elif interp_frames:
                all_frames.extend(interp_frames)
    
    return all_frames


def merge_frames_to_video(frames, output_video, fps=30, crf=18):
    """
    Merge all collected frames into a single high-quality video.
    Uses H.264 encoding with high quality settings.
    """
    # Create temporary directory for sequential frame numbering
    merged_dir = os.path.join(WORKDIR, "merged_frames")
    if os.path.exists(merged_dir):
        shutil.rmtree(merged_dir)
    os.makedirs(merged_dir)
    
    print(f"[INFO] Preparing {len(frames)} frames for video encoding...")
    
    # Copy frames with sequential numbering
    for idx, img in enumerate(frames):
        outname = f"{merged_dir}/{idx:06d}.png"
        subprocess.run(["cp", img, outname], check=True, capture_output=True)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_video), exist_ok=True)
    
    # High-quality video encoding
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


def process_folder(folder_name, times_to_interpolate=5, video_quality_crf=18, output_fps=30):
    """
    Main processing function for a single folder (back or front).
    Processes all videos in the folder and creates one merged output video.
    
    Args:
        folder_name: Name of the folder to process ('back' or 'front')
        times_to_interpolate: Number of interpolation iterations (higher = more frames)
        video_quality_crf: Video quality CRF value (lower = better quality)
        output_fps: Output video framerate
    """
    input_folder = os.path.join(INPUT_CLIPS_DIR, folder_name)
    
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
    print(f"Input folder: {folder_name}")
    print(f"Videos found: {len(videos)}")
    for i, v in enumerate(videos, 1):
        print(f"  {i}. {os.path.basename(v)}")
    print(f"Output: {OUTPUT_DIR}/{folder_name}_interpolated.mp4")
    print(f"Quality: times_to_interpolate={times_to_interpolate}, CRF={video_quality_crf}, FPS={output_fps}")
    print(f"{'='*60}\n")
    
    # Clear output folder
    clear_output_folder(OUTPUT_DIR)
    
    # Clear work directory
    clear_workdir()
    
    # Step 1: Extract frames from all videos
    print("\n[STEP 1] Extracting frames from all videos...")
    video_frame_folders = []
    for i, video in enumerate(videos, 1):
        frame_folder = os.path.join(WORKDIR, f"video_{i:03d}_frames")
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
            last_frame, first_frame, WORKDIR, i + 1,
            times_to_interpolate=times_to_interpolate,
            output_fps=output_fps
        )
        gap_folders.append(gap_dir)
    
    # Step 3: Collect all frames in order
    print("\n[STEP 3] Collecting all frames for final video...")
    all_frames = collect_all_frames(video_frame_folders, gap_folders)
    print(f"[INFO] Total frames collected: {len(all_frames)}")
    
    # Step 4: Create final merged video
    print("\n[STEP 4] Creating final merged video...")
    output_video = os.path.join(OUTPUT_DIR, f"{folder_name}_interpolated.mp4")
    merge_frames_to_video(all_frames, output_video, fps=output_fps, crf=video_quality_crf)
    
    print(f"\n{'='*60}")
    print(f"PROCESSING COMPLETE!")
    print(f"{'='*60}")
    print(f"Output video: {output_video}")
    print(f"Total frames: {len(all_frames)}")
    print(f"Videos processed: {len(videos)}")
    print(f"Gaps interpolated: {len(gap_folders)}")
    print(f"{'='*60}\n")
    
    return output_video


def main():
    # cap TensorFlow GPU memory growth
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:
            print(f"[WARNING] Could not set memory growth: {e}")

    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="FILM Frame Interpolation Pipeline - Batch Video Processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python lab.py --input_folder back
    python lab.py --input_folder front
    python lab.py -i back

The script expects videos named like: {folder_name}_{number}.mp4
  e.g., back_1.mp4, back_2.mp4, ... in inter_clips/back/

Note: Uses direct model calls instead of CLI to avoid timeout issues.
      Default times_to_interpolate=3 for reasonable CPU performance.
      Use higher values (4-5) only with GPU acceleration.
        """
    )
    
    parser.add_argument(
        "-i", "--input_folder",
        type=str,
        required=True,
        choices=["back", "front"],
        help="Name of the input folder to process (back or front)"
    )
    
    parser.add_argument(
        "--times_to_interpolate",
        type=int,
        default=DEFAULT_TIMES_TO_INTERPOLATE,
        help=f"Number of interpolation iterations (default: {DEFAULT_TIMES_TO_INTERPOLATE}). "
             "2=5 frames, 3=9 frames, 4=17 frames, 5=33 frames per gap. "
             "Higher = better quality but slower. Use 2-3 for CPU, 4-5 for GPU."
    )
    
    parser.add_argument(
        "--crf",
        type=int,
        default=DEFAULT_VIDEO_QUALITY_CRF,
        help=f"Video quality CRF value (default: {DEFAULT_VIDEO_QUALITY_CRF}). "
             "Lower = better quality. 18 is visually lossless."
    )
    
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_OUTPUT_FPS,
        help=f"Output video framerate (default: {DEFAULT_OUTPUT_FPS})"
    )
    
    args = parser.parse_args()
    
    # Install requirements first (silent, non-blocking)
    install_requirements()
    
    # Process the specified folder with the provided settings
    process_folder(
        folder_name=args.input_folder,
        times_to_interpolate=args.times_to_interpolate,
        video_quality_crf=args.crf,
        output_fps=args.fps
    )


if __name__ == "__main__":
    main()
