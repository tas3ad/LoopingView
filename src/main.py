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
        marker_ratio=0.60,    # Ratio of black pixels to trigger marker detection
        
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
    - Separate configs for front and back videos
    """
    
    # ============================================================
    # FRONT VIDEO CONFIG
    # ============================================================
    front_config = FOVStabilizerConfig(
        # Input/Output
        input_path="outputs/sep_videos",
        output_dir="outputs/moveless_videos",
        
        # FOV reduction (independent X/Y scaling)
        fov_scale_x=0.7,   # 70% of original width
        fov_scale_y=1.0,   # 100% of original height
        
        # Start at left edge, move right
        start_x=0.1,
        start_y=0.5,
        movement_direction=MovementDirection.RIGHT,
        movement_speed=46.0,
        
        # Boundary behavior with pause and acceleration
        boundary_behavior="pause_bounce",
        pause_frames=2,
        acceleration_ramp=[(0.75, 6)],
        
        # Debug output
        debug_output=True,
        debug_output_dir="debug_fov",
        draw_crop_window=True,
        
        # Filter: None = all videos
        file_filter=None,
    )
    
    # ============================================================
    # BACK VIDEO CONFIG
    # ============================================================
    back_config = FOVStabilizerConfig(
        # Input/Output (same as front)
        input_path="outputs/sep_videos",
        output_dir="outputs/moveless_videos",
        
        # FOV reduction
        fov_scale_x=0.8,   # 80% of original width
        fov_scale_y=1.0,   # 100% of original height
        
        # Start at right edge, move left (opposite of front)
        start_x=0.9,
        start_y=0.5,
        movement_direction=MovementDirection.LEFT,
        movement_speed=46.0,
        
        # Boundary behavior with pause and acceleration
        boundary_behavior="pause_bounce",
        pause_frames=3,
        acceleration_ramp=[(0.75, 6)],
        
        # Debug output
        debug_output=True,
        debug_output_dir="debug_fov",
        draw_crop_window=True,
        
        # Filter: None = all videos
        file_filter=None,
    )
    
    print("\n" + "=" * 60)
    print("STEP 2: FOV Processing with Moving Crop Window")
    print("=" * 60)
    print(f"Input:  {front_config.input_path}")
    print(f"Output: {front_config.output_dir}/")
    print("-" * 60)
    print("FRONT CONFIG:")
    print(f"  FOV Scale: X={front_config.fov_scale_x*100:.0f}%, Y={front_config.fov_scale_y*100:.0f}%")
    print(f"  Direction: {front_config.movement_direction.value}, Speed: {front_config.movement_speed} px/frame")
    print(f"  Start: ({front_config.start_x}, {front_config.start_y}), Boundary: {front_config.boundary_behavior}")
    print("-" * 60)
    print("BACK CONFIG:")
    print(f"  FOV Scale: X={back_config.fov_scale_x*100:.0f}%, Y={back_config.fov_scale_y*100:.0f}%")
    print(f"  Direction: {back_config.movement_direction.value}, Speed: {back_config.movement_speed} px/frame")
    print(f"  Start: ({back_config.start_x}, {back_config.start_y}), Boundary: {back_config.boundary_behavior}")
    print("=" * 60)
    
    results = process_fov_videos(front_config, back_config)
    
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

