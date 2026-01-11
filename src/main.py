#!/usr/bin/env python3
"""
Main entry point for the LoopingView video processing pipeline.

This script provides a complete pipeline:
1. View Separation: Split GoPro video into front/back segments
2. FOV Processing: Reduce FOV and move crop window to counter camera rotation
"""

from view_separation import ViewSeparationConfig, process_video
from fov_stabilizer import (
    FOVStabilizerConfig,
    MovementDirection,
    process_videos as process_fov_videos
)


def run_view_separation():
    """Step 1: Separate video into front/back segments."""
    
    view_separation_config = ViewSeparationConfig(
        # Input video path
        input_video="inputs/gopro_video.mp4",
        
        # ROI (Region of Interest) where the black marker appears
        roi_x=650,
        roi_y=280,
        roi_w=630,
        roi_h=450,
        
        # Detection thresholds
        black_thresh=90,      # Pixel darkness threshold (0-255)
        marker_ratio=0.90,    # Ratio of black pixels to trigger marker detection
        
        # Output settings
        output_dir="outputs/sep_videos",
        start_mode="front",   # Starting view mode ("front" or "back")
        debug_overlay=True,   # Draw ROI and debug info on output videos
    )
    
    print("=" * 60)
    print("STEP 1: View Separation")
    print("=" * 60)
    print(f"Input:  {view_separation_config.input_video}")
    print(f"Output: {view_separation_config.output_dir}/")
    print(f"ROI:    ({view_separation_config.roi_x}, {view_separation_config.roi_y}) - {view_separation_config.roi_w}x{view_separation_config.roi_h}")
    print("=" * 60)
    
    result = process_video(view_separation_config)
    
    print("\n" + "=" * 60)
    print("View Separation Complete!")
    print(f"  Front segments: {result['front_count']}")
    print(f"  Back segments:  {result['back_count']}")
    print(f"  Total frames:   {result['total_frames']}")
    print("=" * 60)
    
    return result


def run_fov_processing():
    """
    Step 2: Process videos with FOV reduction and moving crop window.
    
    This approach:
    - Reduces FOV by cropping into the video
    - Moves crop window at constant speed/direction
    - You control speed and direction to match camera rotation
    """
    
    fov_config = FOVStabilizerConfig(
        # Input: folder with separated videos
        input_path="outputs/sep_videos",
        
        # Output folder
        output_dir="outputs/fov_processed",
        
        # ============================================================
        # FOV REDUCTION
        # ============================================================
        # How much of the original frame to keep (0.0 - 1.0)
        # Smaller = more room to move, but lower resolution
        # 0.6 = 60% of original frame
        fov_scale=0.6,
        
        # ============================================================
        # START POSITION (0.0 - 1.0)
        # ============================================================
        # Where the crop window starts:
        # - (0.0, 0.5) = left edge, middle height
        # - (0.5, 0.5) = center
        # - (1.0, 0.5) = right edge, middle height
        start_x=0.0,  # Start at left
        start_y=0.5,  # Middle height
        
        # ============================================================
        # MOVEMENT DIRECTION & SPEED
        # ============================================================
        # Predefined directions:
        # LEFT, RIGHT, UP, DOWN, LEFT_UP, LEFT_DOWN, RIGHT_UP, RIGHT_DOWN
        # Or use CUSTOM with dx_per_frame/dy_per_frame
        movement_direction=MovementDirection.RIGHT,
        
        # Speed in pixels per frame
        # For 30 FPS video, 3 px/frame = 90 px/second
        movement_speed=3.0,
        
        # For custom diagonal movement:
        # movement_direction=MovementDirection.CUSTOM,
        # dx_per_frame=2.5,   # positive = right, negative = left
        # dy_per_frame=-0.5,  # positive = down, negative = up
        
        # ============================================================
        # BOUNDARY BEHAVIOR
        # ============================================================
        # What happens when crop window reaches edge:
        # - "stop": Stay at edge
        # - "bounce": Reverse direction
        # - "wrap": Jump to opposite edge
        boundary_behavior="stop",
        
        # ============================================================
        # DEBUG OUTPUT
        # ============================================================
        debug_output=True,
        debug_output_dir="debug_fov",
        draw_crop_window=True,
        
        # Filter: None = all videos, "front" = only front_*.mp4
        file_filter=None,
    )
    
    print("\n" + "=" * 60)
    print("STEP 2: FOV Processing with Moving Crop Window")
    print("=" * 60)
    print(f"Input:  {fov_config.input_path}")
    print(f"Output: {fov_config.output_dir}/")
    print(f"FOV Scale: {fov_config.fov_scale} ({fov_config.fov_scale*100:.0f}% of original)")
    print(f"Direction: {fov_config.movement_direction.value}")
    print(f"Speed: {fov_config.movement_speed} px/frame")
    print("=" * 60)
    
    results = process_fov_videos(fov_config)
    
    return results


def main():
    """Run the complete pipeline."""
    
    print("\n" + "=" * 60)
    print("  LoopingView - Video Processing Pipeline")
    print("=" * 60 + "\n")
    
    # Step 1: View Separation
    sep_result = run_view_separation()
    
    # Step 2: FOV Processing
    fov_results = run_fov_processing()
    
    # Final Summary
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Separated videos: {sep_result['front_count'] + sep_result['back_count']}")
    print(f"  FOV processed: {len([r for r in fov_results.values() if r.get('status') == 'success'])}")
    print("=" * 60)


if __name__ == "__main__":
    main()

