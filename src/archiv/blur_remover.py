#!/usr/bin/env python3
"""
Blur Remover - Repair noisy/blurred pixels in the last frame of videos

============================================================
METHODS:
1. fastNlMeans - Best quality denoising
2. bilateral   - Edge-preserving smoothing
3. sharpen     - Unsharp mask sharpening
4. combined    - Denoise + sharpen
============================================================
"""

import cv2
import numpy as np
import os
from dataclasses import dataclass
from typing import Optional, List


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class BlurRemoverConfig:
    """Configuration for blur removal on last frame."""
    
    # Input/Output paths
    input_path: str = "outputs/moveless_videos"
    output_dir: str = "outputs/denoised_videos"
    
    # Repair method: "fastNlMeans", "bilateral", "sharpen", "combined"
    method: str = "combined"
    
    # Denoising strength (for fastNlMeans and bilateral)
    denoise_strength: int = 10
    
    # Sharpening parameters
    sharpen_amount: float = 1.5  # How much to sharpen (1.0 = none, 2.0 = strong)
    sharpen_radius: int = 1      # Blur radius for unsharp mask
    
    # Debug: save input/output side by side
    debug_output: bool = True
    debug_output_dir: str = "debug_frames"
    
    # File filter
    file_filter: Optional[str] = None


# ============================================================
# BLUR REMOVER
# ============================================================

class BlurRemover:
    """
    Remove blur and noise from a single frame.
    """
    
    def __init__(self, config: BlurRemoverConfig):
        self.config = config
    
    def denoise_fastNlMeans(self, frame: np.ndarray) -> np.ndarray:
        """Non-local means denoising."""
        return cv2.fastNlMeansDenoisingColored(
            frame, None,
            h=self.config.denoise_strength,
            hForColorComponents=self.config.denoise_strength,
            templateWindowSize=7,
            searchWindowSize=21
        )
    
    def denoise_bilateral(self, frame: np.ndarray) -> np.ndarray:
        """Bilateral filter - edge preserving smoothing."""
        return cv2.bilateralFilter(
            frame, 9, 
            self.config.denoise_strength * 5, 
            self.config.denoise_strength * 5
        )
    
    def sharpen(self, frame: np.ndarray) -> np.ndarray:
        """Unsharp mask sharpening."""
        # Create blurred version
        radius = self.config.sharpen_radius * 2 + 1
        blurred = cv2.GaussianBlur(frame, (radius, radius), 0)
        
        # Unsharp mask: original + (original - blurred) * amount
        amount = self.config.sharpen_amount
        sharpened = cv2.addWeighted(
            frame, 1.0 + amount,
            blurred, -amount,
            0
        )
        
        return np.clip(sharpened, 0, 255).astype(np.uint8)
    
    def repair_frame(self, frame: np.ndarray) -> np.ndarray:
        """Repair a single frame based on configured method."""
        method = self.config.method
        
        if method == "fastNlMeans":
            return self.denoise_fastNlMeans(frame)
        
        elif method == "bilateral":
            return self.denoise_bilateral(frame)
        
        elif method == "sharpen":
            return self.sharpen(frame)
        
        elif method == "combined":
            # First denoise, then sharpen
            denoised = self.denoise_fastNlMeans(frame)
            return self.sharpen(denoised)
        
        else:
            return frame


# ============================================================
# DEBUG: SIDE BY SIDE COMPARISON
# ============================================================

def create_comparison_image(
    input_frame: np.ndarray, 
    output_frame: np.ndarray,
    video_name: str,
    method: str
) -> np.ndarray:
    """Create side-by-side comparison image with labels."""
    h, w = input_frame.shape[:2]
    
    # Create combined image (input | output)
    combined = np.zeros((h + 60, w * 2 + 10, 3), dtype=np.uint8)
    combined[:] = (40, 40, 40)  # Dark gray background
    
    # Place images
    combined[50:50+h, 0:w] = input_frame
    combined[50:50+h, w+10:w*2+10] = output_frame
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(combined, "INPUT (Original)", (10, 35), font, 1.0, (100, 100, 255), 2)
    cv2.putText(combined, "OUTPUT (Repaired)", (w + 20, 35), font, 1.0, (100, 255, 100), 2)
    
    # Add info at bottom
    info_text = f"{video_name} | Method: {method}"
    cv2.putText(combined, info_text, (10, h + 55), font, 0.6, (200, 200, 200), 1)
    
    # Add divider line
    cv2.line(combined, (w + 5, 50), (w + 5, h + 50), (100, 100, 100), 2)
    
    return combined


# ============================================================
# VIDEO PROCESSING
# ============================================================

def get_last_frame(video_path: str) -> np.ndarray:
    """Extract the last frame from a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if n_frames <= 0:
        raise ValueError(f"Video has no frames: {video_path}")
    
    # Seek to last frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, n_frames - 1)
    ret, frame = cap.read()
    cap.release()
    
    if not ret or frame is None:
        raise ValueError(f"Cannot read last frame from: {video_path}")
    
    return frame


def process_video_last_frame(
    input_video: str,
    output_image: str,
    config: BlurRemoverConfig,
    debug_image: Optional[str] = None
) -> dict:
    """Process only the last frame of a video."""
    
    # Get last frame
    last_frame = get_last_frame(input_video)
    h, w = last_frame.shape[:2]
    
    print(f"  Frame size: {w}x{h}")
    print(f"  Method: {config.method}")
    
    # Repair the frame
    remover = BlurRemover(config)
    repaired_frame = remover.repair_frame(last_frame)
    
    # Save repaired frame
    cv2.imwrite(output_image, repaired_frame)
    
    # Save debug comparison if enabled
    if debug_image:
        video_name = os.path.basename(input_video)
        comparison = create_comparison_image(
            last_frame, repaired_frame, video_name, config.method
        )
        cv2.imwrite(debug_image, comparison)
    
    return {
        "width": w,
        "height": h,
        "method": config.method
    }


# ============================================================
# BATCH PROCESSING
# ============================================================

def get_video_files(input_path: str, file_filter: Optional[str] = None) -> List[str]:
    """Find all video files."""
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    
    if os.path.isfile(input_path):
        return [input_path]
    
    if os.path.isdir(input_path):
        files = []
        for root, dirs, filenames in os.walk(input_path):
            for filename in filenames:
                ext = os.path.splitext(filename)[1].lower()
                if ext in video_extensions:
                    if file_filter is None or file_filter in filename:
                        files.append(os.path.join(root, filename))
        return sorted(files)
    
    return []


def process_videos(config: Optional[BlurRemoverConfig] = None) -> dict:
    """Process last frame of all videos."""
    
    if config is None:
        config = BlurRemoverConfig()
    
    # Create output directories
    os.makedirs(config.output_dir, exist_ok=True)
    front_output_dir = os.path.join(config.output_dir, "front")
    back_output_dir = os.path.join(config.output_dir, "back")
    os.makedirs(front_output_dir, exist_ok=True)
    os.makedirs(back_output_dir, exist_ok=True)
    
    if config.debug_output:
        debug_dir = os.path.join(config.output_dir, config.debug_output_dir)
        os.makedirs(debug_dir, exist_ok=True)
        os.makedirs(os.path.join(debug_dir, "front"), exist_ok=True)
        os.makedirs(os.path.join(debug_dir, "back"), exist_ok=True)
    
    # Find input videos
    front_input_dir = os.path.join(config.input_path, "front")
    back_input_dir = os.path.join(config.input_path, "back")
    
    front_videos = get_video_files(front_input_dir, config.file_filter)
    back_videos = get_video_files(back_input_dir, config.file_filter)
    video_files = front_videos + back_videos
    
    if not video_files:
        print(f"No video files found in: {config.input_path}")
        return {}
    
    print("=" * 60)
    print("Blur Remover - Last Frame Repair")
    print("=" * 60)
    print(f"Input: {config.input_path}")
    print(f"  Front videos: {len(front_videos)}")
    print(f"  Back videos: {len(back_videos)}")
    print(f"Output: {config.output_dir}")
    print("-" * 60)
    print("CONFIG:")
    print(f"  Method: {config.method}")
    print(f"  Denoise strength: {config.denoise_strength}")
    print(f"  Sharpen amount: {config.sharpen_amount}")
    print("-" * 60)
    
    results = {}
    front_index = 1
    back_index = 1
    
    for i, video_path in enumerate(video_files):
        video_name = os.path.basename(video_path)
        print(f"\n[{i+1}/{len(video_files)}] Processing: {video_name}")
        
        # Determine category and output paths
        if "front" in video_path.lower():
            category = "front"
            output_filename = f"repaired_front_{front_index}.png"
            debug_filename = f"comparison_front_{front_index}.png"
            output_path = os.path.join(front_output_dir, output_filename)
            front_index += 1
        elif "back" in video_path.lower():
            category = "back"
            output_filename = f"repaired_back_{back_index}.png"
            debug_filename = f"comparison_back_{back_index}.png"
            output_path = os.path.join(back_output_dir, output_filename)
            back_index += 1
        else:
            category = "unknown"
            base_name = os.path.splitext(video_name)[0]
            output_filename = f"repaired_{base_name}.png"
            debug_filename = f"comparison_{base_name}.png"
            output_path = os.path.join(config.output_dir, output_filename)
        
        print(f"  Category: {category} -> {output_filename}")
        
        # Debug path
        debug_path = None
        if config.debug_output:
            if category in ["front", "back"]:
                debug_path = os.path.join(
                    config.output_dir, config.debug_output_dir, category, debug_filename
                )
            else:
                debug_path = os.path.join(
                    config.output_dir, config.debug_output_dir, debug_filename
                )
        
        try:
            stats = process_video_last_frame(video_path, output_path, config, debug_path)
            results[video_name] = {"status": "success", "category": category, **stats}
            print(f"  ✓ Done: {stats['width']}x{stats['height']} repaired")
            if debug_path:
                print(f"  ✓ Debug comparison saved")
            
        except Exception as e:
            results[video_name] = {"status": "error", "category": category, "error": str(e)}
            print(f"  ✗ Error: {e}")
    
    print("\n" + "=" * 60)
    print("BLUR REMOVAL COMPLETE")
    print(f"Processed: {len(results)} videos")
    print("=" * 60)
    
    return results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    config = BlurRemoverConfig(
        input_path="outputs/moveless_videos",
        output_dir="outputs/denoised_videos",
        
        # Method: "fastNlMeans", "bilateral", "sharpen", "combined"
        method="combined",
        
        # Denoising strength (5-15 recommended)
        denoise_strength=10,
        
        # Sharpening (1.0 = none, 1.5 = moderate, 2.0 = strong)
        sharpen_amount=1.5,
        sharpen_radius=1,
        
        # Save input/output comparison images
        debug_output=True,
    )
    
    process_videos(config)
