#!/usr/bin/env python3
"""
Extract all frames from videos as pictures.
"""

import cv2
import os
from typing import List


def get_video_files(input_path: str) -> List[str]:
    """Find all video files recursively."""
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    files = []
    
    for root, dirs, filenames in os.walk(input_path):
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext in video_extensions:
                files.append(os.path.join(root, filename))
    
    return sorted(files)


def extract_frames(video_path: str, output_dir: str) -> int:
    """Extract all frames from a video and save as PNG images."""
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ✗ Cannot open: {video_path}")
        return 0
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Save frame as PNG
        frame_filename = f"frame_{frame_count:04d}.png"
        frame_path = os.path.join(output_dir, frame_filename)
        cv2.imwrite(frame_path, frame)
        frame_count += 1
    
    cap.release()
    return frame_count


def main():
    input_path = "outputs/sep_videos"
    output_base = "outputs/sep_videos_frames"
    
    # Find all videos
    video_files = get_video_files(input_path)
    
    if not video_files:
        print(f"No video files found in: {input_path}")
        return
    
    print("=" * 60)
    print("Frame Extractor")
    print("=" * 60)
    print(f"Input: {input_path}")
    print(f"Output: {output_base}")
    print(f"Videos found: {len(video_files)}")
    print("-" * 60)
    
    total_frames = 0
    
    for i, video_path in enumerate(video_files):
        video_name = os.path.basename(video_path)
        video_name_no_ext = os.path.splitext(video_name)[0]
        
        # Determine category (front/back) from path
        if "front" in video_path.lower():
            category = "front"
        elif "back" in video_path.lower():
            category = "back"
        else:
            category = "other"
        
        # Create output folder: output_base/category/video_name/
        output_dir = os.path.join(output_base, category, video_name_no_ext)
        
        print(f"\n[{i+1}/{len(video_files)}] {video_name}")
        print(f"  Category: {category}")
        print(f"  Output: {output_dir}")
        
        frame_count = extract_frames(video_path, output_dir)
        total_frames += frame_count
        
        print(f"  ✓ Extracted {frame_count} frames")
    
    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETE")
    print(f"Total frames extracted: {total_frames}")
    print(f"Output directory: {output_base}")
    print("=" * 60)


if __name__ == "__main__":
    main()
