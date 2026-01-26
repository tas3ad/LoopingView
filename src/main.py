#!/usr/bin/env python3
"""
LoopingView - Video Processing Pipeline

This script provides a complete pipeline:
0. Segment Extraction: Extract a specific time segment from the source video
1. View Separation: Split GoPro video into front/back segments
2. Outlier Cleanup: Remove videos with significantly fewer frames
3. FOV Processing: Reduce FOV and move crop window to counter camera rotation

Author: LoopingView Project
Version: 1.0.0
"""

# Project Info
PROJECT_NAME = "LoopingView"
PROJECT_VERSION = "1.0.0"
PROJECT_AUTHOR = "Moh'd Halhouli, Taha Ass`ad, Mohammad Mahdi Maktabi"

# Step Authors (fill in your names)
AUTHOR_STEP0 = "Moh'd Halhouli"  # Segment Extraction
AUTHOR_STEP1 = "Mohammad Mahdi Maktabi"  # View Separation
AUTHOR_STEP2 = "Moh'd Halhouli"  # Outlier Cleanup
AUTHOR_STEP3 = "Moh'd Halhouli"  # FOV Processing
AUTHOR_STEP4 = "Taha Ass`ad"  # FILM Interpolation

from extract_segment import ExtractSegmentConfig, extract_segment, delete_output_folder
from view_separation import ViewSeparationConfig, process_video
from fov_stabilizer import (
    FOVStabilizerConfig,
    MovementDirection,
    process_videos as process_fov_videos
)
from cleanup_outliers import CleanupConfig, cleanup_process
from film_interpolate import (
    FilmInterpolatorConfig,
    process_folder as process_film_interpolation,
    ensure_model_exists,
    get_sorted_videos,
    DEFAULT_INPUT_DIR as FILM_INPUT_DIR,
    DEFAULT_OUTPUT_DIR as FILM_OUTPUT_DIR,
    DEFAULT_MODEL_PATH as FILM_MODEL_PATH,
)


def run_extract_segment():
    """Step 0: Extract a specific time segment from the source video."""
    
    extract_config = ExtractSegmentConfig(
        input_video="inputs/original_gopro.mp4",
        output_video="inputs/seg_gopro_video.mp4",
        start_time="00:06:09",
        end_time="00:06:23",
    )
    
    print("=" * 60)
    print("STEP 0: Segment Extraction")
    print(f"Author: {AUTHOR_STEP0} | Module: extract_segment.py")
    print("=" * 60)
    print(f"Input:  {extract_config.input_video}")
    print(f"Output: {extract_config.output_video}")
    print(f"Start:  {extract_config.start_time}")
    print(f"End:    {extract_config.end_time}")
    print("=" * 60)
    
    success = extract_segment(extract_config)
    
    print("\n" + "=" * 60)
    print("Segment Extraction Complete!" if success else "Segment Extraction Failed!")
    print("=" * 60)
    
    return success


def run_view_separation():
    """Step 1: Separate video into front/back segments."""
    
    view_separation_config = ViewSeparationConfig(
        # Input video path
        input_video="inputs/seg_gopro_video.mp4",
        
        # ROI (Region of Interest) where the black marker appears
        roi_x=870,
        roi_y=400,
        roi_w=930,
        roi_h=600,
        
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
    print(f"Author: {AUTHOR_STEP1} | Module: view_separation.py")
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


def run_cleanup():
    """Step 2: Remove outlier videos with significantly fewer frames."""
    
    cleanup_config = CleanupConfig(
        input_dir="outputs/sep_videos",
        threshold_divisor=3/2,  # Videos with frames < median/1.5 are deleted
        debug_subdir="debug_videos"
    )
    
    print("\n" + "=" * 60)
    print("STEP 2: Outlier Cleanup")
    print(f"Author: {AUTHOR_STEP2} | Module: cleanup_outliers.py")
    print("=" * 60)
    print(f"Input:  {cleanup_config.input_dir}")
    print(f"Threshold: median / {cleanup_config.threshold_divisor}")
    print("=" * 60)
    
    cleanup_process(cleanup_config)
    
    print("\n" + "=" * 60)
    print("Outlier Cleanup Complete!")
    print("=" * 60)


def run_fov_processing():
    """
    Step 3: Process videos with FOV reduction and moving crop window.
    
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
        # Paths
        input_path="outputs/sep_videos",
        output_dir="outputs/moveless_videos",
        
        # FOV: Keep 70% width, full height
        fov_scale_x=0.7,
        fov_scale_y=1.0,
        
        # Start at left edge, move right (to counter leftward camera rotation)
        start_x=0.0,
        movement_direction=MovementDirection.RIGHT,
        movement_speed=35.0,
        
        # Pause 4 frames at edges, then accelerate gradually
        pause_frames=4,
        acceleration_ramp=[(0.65, 10), (0.85, 10)],
        
        # Enable debug output
        debug_output=True,
        draw_crop_window=True,
    )
    
    # ============================================================
    # BACK VIDEO CONFIG
    # ============================================================
    back_config = FOVStabilizerConfig(
        # Paths (same as front)
        input_path="outputs/sep_videos",
        output_dir="outputs/moveless_videos",
        
        # FOV: Keep 80% width, full height
        fov_scale_x=0.8,
        fov_scale_y=1.0,
        
        # Start at 70% from left, move left (to counter rightward camera rotation)
        start_x=0.70,
        movement_direction=MovementDirection.LEFT,
        movement_speed=37.0,
        
        # Pause 6 frames at edges, then accelerate gradually
        pause_frames=6,
        acceleration_ramp=[(0.65, 20)],
        
        # Enable debug output
        debug_output=True,
        draw_crop_window=True,
    )
    
    print("\n" + "=" * 60)
    print("STEP 3: FOV Processing with Moving Crop Window")
    print(f"Author: {AUTHOR_STEP3} | Module: fov_stabilizer.py")
    print("=" * 60)
    print(f"Input:  {front_config.input_path}")
    print(f"Output: {front_config.output_dir}/")
    print("-" * 60)
    print("FRONT CONFIG:")
    print(f"  FOV Scale: X={front_config.fov_scale_x*100:.0f}%, Y={front_config.fov_scale_y*100:.0f}%")
    print(f"  Direction: {front_config.movement_direction.value}, Speed: {front_config.movement_speed} px/frame")
    print(f"  Start X: {front_config.start_x}, Pause: {front_config.pause_frames} frames")
    print("-" * 60)
    print("BACK CONFIG:")
    print(f"  FOV Scale: X={back_config.fov_scale_x*100:.0f}%, Y={back_config.fov_scale_y*100:.0f}%")
    print(f"  Direction: {back_config.movement_direction.value}, Speed: {back_config.movement_speed} px/frame")
    print(f"  Start X: {back_config.start_x}, Pause: {back_config.pause_frames} frames")
    print("=" * 60)
    
    results = process_fov_videos(front_config, back_config)
    
    return results


def run_film_interpolation():
    """
    Step 4: FILM Frame Interpolation
    
    Uses Google's FILM model to generate smooth interpolated frames
    between video clips, creating seamless transitions.
    
    Settings per folder:
    - front: times_to_interpolate=5 (33 frames), +12 duplicates
    - back:  times_to_interpolate=6 (65 frames), +3 duplicates
    """
    
    print("\n" + "=" * 60)
    print("STEP 4: FILM Frame Interpolation")
    print(f"Author: {AUTHOR_STEP4} | Module: film_interpolate.py")
    print("=" * 60)
    print(f"Input:  {FILM_INPUT_DIR}")
    print(f"Output: {FILM_OUTPUT_DIR}")
    print("-" * 60)
    print("FRONT CONFIG: times_to_interpolate=5 (33 frames), +12 duplicates")
    print("BACK CONFIG:  times_to_interpolate=6 (65 frames), +3 duplicates")
    print("=" * 60)
    
    # Ensure FILM model is available
    if not ensure_model_exists(FILM_MODEL_PATH):
        print("[ERROR] FILM model not available. Skipping interpolation.")
        return {"status": "failed", "reason": "model_not_found"}
    
    results = {}
    folders_to_process = ["front", "back"]
    
    for folder_name in folders_to_process:
        # Check if input folder exists
        import os
        input_folder = os.path.join(FILM_INPUT_DIR, folder_name)
        if not os.path.exists(input_folder):
            print(f"\n[SKIP] Input folder does not exist: {input_folder}")
            results[folder_name] = {"status": "skipped", "reason": "folder_not_found"}
            continue
        
        # Check if there are videos to process
        videos = get_sorted_videos(input_folder)
        if len(videos) < 2:
            print(f"\n[SKIP] Need at least 2 videos for {folder_name}. Found: {len(videos)}")
            results[folder_name] = {"status": "skipped", "reason": "insufficient_videos"}
            continue
        
        # Configure based on folder
        if folder_name == "front":
            times_to_interpolate = 5   # 33 frames per gap
            duplicate_frames = 9 + 2      # duplicated frames
        else:  # back
            times_to_interpolate = 6   # 65 frames per gap
            duplicate_frames = 0 + 2       # duplicated frames
        
        config = FilmInterpolatorConfig(
            folder_name=folder_name,
            input_dir=FILM_INPUT_DIR,
            output_dir=FILM_OUTPUT_DIR,
            model_path=FILM_MODEL_PATH,
            times_to_interpolate=times_to_interpolate,
            duplicate_frames=duplicate_frames,
            output_fps=60,
            video_quality_crf=18,
            enable_post_processing=True,
        )
        
        try:
            output_video = process_film_interpolation(config)
            results[folder_name] = {"status": "success", "output": output_video}
        except Exception as e:
            print(f"[ERROR] Failed to process {folder_name}: {e}")
            results[folder_name] = {"status": "failed", "error": str(e)}
    
    print("\n" + "=" * 60)
    print("FILM Interpolation Complete!")
    for folder, result in results.items():
        status = result.get("status", "unknown")
        if status == "success":
            print(f"  {folder}: ✓ {result.get('output', '')}")
        else:
            print(f"  {folder}: ✗ {status} - {result.get('reason', result.get('error', ''))}")
    print("=" * 60)
    
    return results


def main():
    """Run the complete pipeline."""
    
    print("\n" + "=" * 60)
    print(f"  {PROJECT_NAME} v{PROJECT_VERSION}")
    print(f"  Author: {PROJECT_AUTHOR}")
    print("  Video Processing Pipeline")
    print("=" * 60 + "\n")
    
    # IMPORTANT: Delete old outputs to prevent mixing with new ones
    delete_output_folder("outputs")
    
    # Step 0: Segment Extraction
    extract_success = run_extract_segment()
    if not extract_success:
        print("Pipeline aborted due to extraction failure.")
        return
    
    # Step 1: View Separation
    sep_result = run_view_separation()
    
    # Step 2: Outlier Cleanup
    run_cleanup()
    
    # Step 3: FOV Processing
    fov_results = run_fov_processing()
    
    # Step 4: FILM Interpolation
    film_results = run_film_interpolation()
    
    # Final Summary
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Separated videos: {sep_result['front_count'] + sep_result['back_count']}")
    print(f"  FOV processed: {len([r for r in fov_results.values() if r.get('status') == 'success'])}")
    print(f"  FILM interpolated: {len([r for r in film_results.values() if r.get('status') == 'success'])}")
    print("=" * 60)


if __name__ == "__main__":
    main()

