#!/usr/bin/env python3
"""
Blur Remover - Repair noisy/blurred pixels in the last frame of videos

============================================================
METHODS (Pixel Grouping):
1. meanshift   - Groups pixels by color AND spatial proximity (best for motion blur)
2. bilateral   - Edge-preserving smoothing + color quantization
3. kmeans      - K-means color clustering (reduces to K dominant colors)
4. combined    - Mean shift + sharpen for crisp edges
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
    
    # Repair method: "meanshift", "bilateral", "kmeans", "combined"
    method: str = "meanshift"
    
    # Mean Shift parameters
    spatial_radius: int = 10    # How far to look spatially (pixels)
    color_radius: int = 30      # How similar colors must be to group (0-255)
    
    # Bilateral + Quantization parameters
    bilateral_d: int = 9        # Filter diameter
    bilateral_sigma: int = 75   # Sigma for color and space
    n_color_levels: int = 32    # Color quantization levels per channel
    
    # K-Means parameters
    k_colors: int = 16          # Number of color clusters
    
    # Sharpening (for combined method)
    sharpen_amount: float = 0.5  # How much to sharpen (0 = none, 1.0 = strong)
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
    Remove blur and noise by grouping similar pixels.
    """
    
    def __init__(self, config: BlurRemoverConfig):
        self.config = config
    
    def meanshift_clean(self, frame: np.ndarray) -> np.ndarray:
        """
        Mean Shift Filtering - groups pixels by color AND spatial proximity.
        Best for cleaning motion blur artifacts.
        
        spatial_radius: how far to look for similar pixels (in pixels)
        color_radius: how similar colors must be to group together (0-255)
        """
        return cv2.pyrMeanShiftFiltering(
            frame,
            sp=self.config.spatial_radius,
            sr=self.config.color_radius
        )
    
    def bilateral_quantize(self, frame: np.ndarray) -> np.ndarray:
        """
        Bilateral filter + color quantization.
        Groups similar colors while preserving edges, then snaps to discrete values.
        """
        # Step 1: Edge-preserving smoothing
        smoothed = cv2.bilateralFilter(
            frame,
            d=self.config.bilateral_d,
            sigmaColor=self.config.bilateral_sigma,
            sigmaSpace=self.config.bilateral_sigma
        )
        
        # Step 2: Color quantization - reduce to fewer distinct colors
        # This "snaps" blurred intermediate values to cleaner values
        n = self.config.n_color_levels
        step = 256 // n
        quantized = (smoothed // step) * step + step // 2
        
        return np.clip(quantized, 0, 255).astype(np.uint8)
    
    def kmeans_quantize(self, frame: np.ndarray) -> np.ndarray:
        """
        K-Means color clustering - reduces image to K dominant colors.
        Good for creating clean, poster-like results.
        """
        k = self.config.k_colors
        
        # Reshape to pixel list
        h, w = frame.shape[:2]
        pixels = frame.reshape((-1, 3)).astype(np.float32)
        
        # K-means clustering
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(
            pixels, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS
        )
        
        # Map pixels to cluster centers
        centers = centers.astype(np.uint8)
        quantized = centers[labels.flatten()].reshape((h, w, 3))
        
        return quantized
    
    def sharpen(self, frame: np.ndarray) -> np.ndarray:
        """Unsharp mask sharpening to restore edge crispness."""
        if self.config.sharpen_amount <= 0:
            return frame
        
        radius = self.config.sharpen_radius * 2 + 1
        blurred = cv2.GaussianBlur(frame, (radius, radius), 0)
        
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
        
        if method == "meanshift":
            return self.meanshift_clean(frame)
        
        elif method == "bilateral":
            return self.bilateral_quantize(frame)
        
        elif method == "kmeans":
            return self.kmeans_quantize(frame)
        
        elif method == "combined":
            # Mean shift to group pixels, then sharpen for crisp edges
            cleaned = self.meanshift_clean(frame)
            return self.sharpen(cleaned)
        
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
    if config.method == "meanshift":
        print(f"  Spatial radius: {config.spatial_radius}")
        print(f"  Color radius: {config.color_radius}")
    elif config.method == "bilateral":
        print(f"  Bilateral sigma: {config.bilateral_sigma}")
        print(f"  Color levels: {config.n_color_levels}")
    elif config.method == "kmeans":
        print(f"  K colors: {config.k_colors}")
    elif config.method == "combined":
        print(f"  Spatial radius: {config.spatial_radius}")
        print(f"  Color radius: {config.color_radius}")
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
        
        # Method: "meanshift" (best), "bilateral", "kmeans", "combined"
        method="combined",
        
        # Mean Shift parameters (for meanshift and combined)
        spatial_radius=15,   # How far to look spatially (5-20)
        color_radius=15,     # Color similarity threshold (20-50)
        
        # Bilateral + Quantization (for bilateral method)
        bilateral_sigma=100,
        n_color_levels=24,
        
        # K-Means (for kmeans method)
        k_colors=32,
        
        # Sharpening (for combined method)
        sharpen_amount=0.5,
        sharpen_radius=1,
        
        # Save input/output comparison images
        debug_output=True,
    )
    
    process_videos(config)
