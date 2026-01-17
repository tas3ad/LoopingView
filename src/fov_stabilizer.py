#!/usr/bin/env python3
"""
================================================================================
FOV STABILIZER - Video Stabilization via Moving Crop Window
================================================================================

ABSTRACT:
---------
This module provides video stabilization for rotating camera footage by using
a "moving crop window" technique. Instead of complex motion tracking or frame
warping, it crops a smaller region from each frame and moves that crop window
in the opposite direction of the camera's rotation, effectively canceling out
the perceived motion.

PROBLEM SOLVED:
---------------
When a camera rotates (pans) while recording, the entire scene appears to move.
This is often undesirable, especially for 360° or looping video setups where
the camera continuously rotates. Traditional stabilization would try to warp
frames, but this approach is simpler and more predictable.

HOW IT WORKS:
-------------
1. REDUCE FOV: Crop a smaller region from each frame (e.g., 70% width)
   - This creates "headroom" for the crop window to move within the frame
   - Trade-off: smaller FOV means lower effective resolution

2. MOVE THE CROP WINDOW: Each frame, shift the crop window position
   - If camera rotates RIGHT → move crop window LEFT (and vice versa)
   - Speed should match the rotation speed to cancel out motion
   - Result: objects in the scene appear stationary

3. PAUSE-BOUNCE AT EDGES: When crop window hits frame boundary:
   - Pause for a configurable number of frames
   - Reverse direction and continue
   - Optional acceleration ramp for smooth direction changes

VISUAL REPRESENTATION:
----------------------
    Original Frame (1920x1080)
    ┌─────────────────────────────────────────┐
    │                                         │
    │   ┌─────────────────┐                   │
    │   │   Crop Window   │ ──────────────►   │  Window moves RIGHT
    │   │   (1344x1080)   │   over time       │  to counter LEFT rotation
    │   └─────────────────┘                   │
    │                                         │
    └─────────────────────────────────────────┘
    
    Output: Only the crop window content (1344x1080)

USE CASE - LOOPING VIEW PROJECT:
--------------------------------
This is designed for a dual-camera 360° video setup:
- FRONT camera: rotates in one direction → crop moves opposite
- BACK camera: rotates opposite direction → crop moves other way
- Result: Both views appear stationary despite continuous rotation

CONFIGURATION PARAMETERS:
-------------------------
- fov_scale_x/y: How much of original frame to keep (0.7 = 70%)
- start_x: Where crop window starts (0.0=left, 1.0=right)
- movement_direction: LEFT or RIGHT
- movement_speed: Pixels per frame to move
- pause_frames: How long to pause at edges before bouncing
- acceleration_ramp: Gradual speed increase after pause

================================================================================
"""

import cv2
import numpy as np
import os
from dataclasses import dataclass
from typing import Optional, Tuple, List
from enum import Enum


# ================================================================================
# CONFIGURATION CLASSES
# ================================================================================

class MovementDirection(Enum):
    """
    Defines the horizontal direction the crop window moves.
    
    Choose based on camera rotation:
    - Camera rotates LEFT  → use RIGHT (crop moves right to compensate)
    - Camera rotates RIGHT → use LEFT  (crop moves left to compensate)
    
    The crop window movement should be OPPOSITE to camera rotation
    to cancel out the apparent motion in the output video.
    """
    LEFT = "left"    # Crop window moves leftward (compensates for rightward camera rotation)
    RIGHT = "right"  # Crop window moves rightward (compensates for leftward camera rotation)


@dataclass
class FOVStabilizerConfig:
    """
    Configuration for FOV-based video stabilization.
    
    This dataclass holds all parameters needed to process a video.
    Default values are empty/neutral - you MUST configure these
    for your specific video setup.
    
    PARAMETER GROUPS:
    -----------------
    
    1. INPUT/OUTPUT PATHS:
       - input_path: Directory containing source videos
       - output_dir: Directory for stabilized output videos
    
    2. FOV (FIELD OF VIEW) REDUCTION:
       - fov_scale_x: Horizontal crop ratio (0.0-1.0)
       - fov_scale_y: Vertical crop ratio (0.0-1.0)
       
       Example: fov_scale_x=0.7 means output is 70% of original width
       Smaller values = more room for crop window movement, but lower resolution
    
    3. STARTING POSITION:
       - start_x: Where crop window begins horizontally (0.0-1.0)
         0.0 = left edge, 0.5 = center, 1.0 = right edge
       - start_y: Vertical position (usually 0.5 for center)
    
    4. MOVEMENT PARAMETERS:
       - movement_direction: LEFT or RIGHT
       - movement_speed: Pixels to move per frame
       
       To calculate speed: rotation_degrees_per_frame * pixels_per_degree
       Or empirically: adjust until objects appear stationary
    
    5. BOUNCE BEHAVIOR:
       - pause_frames: Frames to wait at edge before reversing
       - acceleration_ramp: List of (speed_multiplier, frame_count) tuples
         for gradual acceleration after pause
    
    6. DEBUG OPTIONS:
       - debug_output: Whether to generate debug videos
       - debug_output_dir: Subdirectory for debug videos
       - draw_crop_window: Whether to draw overlay on debug video
    """
    
    # ─────────────────────────────────────────────────────────────────────────
    # INPUT/OUTPUT PATHS
    # ─────────────────────────────────────────────────────────────────────────
    input_path: str = ""   # Path to input video directory (must be set)
    output_dir: str = ""   # Path to output directory (must be set)
    
    # ─────────────────────────────────────────────────────────────────────────
    # FOV REDUCTION SETTINGS
    # ─────────────────────────────────────────────────────────────────────────
    # How much of the original frame to keep (0.0 to 1.0)
    # Smaller values = more movement range but lower resolution
    # Typical values: 0.6 to 0.8
    fov_scale_x: float = 0.0  # Horizontal scale (must be set, e.g., 0.7)
    fov_scale_y: float = 0.0  # Vertical scale (must be set, e.g., 1.0 for full height)
    
    # ─────────────────────────────────────────────────────────────────────────
    # STARTING POSITION
    # ─────────────────────────────────────────────────────────────────────────
    # Where the crop window starts (0.0 to 1.0)
    # 0.0 = left/top edge, 0.5 = center, 1.0 = right/bottom edge
    start_x: float = 0.5  # Horizontal start (0.0=left, 1.0=right)
    start_y: float = 0.5  # Vertical start (usually 0.5 for centered)
    
    # ─────────────────────────────────────────────────────────────────────────
    # MOVEMENT PARAMETERS
    # ─────────────────────────────────────────────────────────────────────────
    movement_direction: MovementDirection = MovementDirection.RIGHT  # Direction to move
    movement_speed: float = 0.0  # Pixels per frame (must be set based on rotation speed)
    
    # ─────────────────────────────────────────────────────────────────────────
    # PAUSE-BOUNCE BEHAVIOR
    # ─────────────────────────────────────────────────────────────────────────
    # When crop window reaches edge, it pauses then reverses direction
    pause_frames: int = 0  # Frames to pause at edge (0 = immediate bounce)
    
    # Acceleration ramp after pause: list of (speed_multiplier, num_frames)
    # Example: [(0.25, 2), (0.5, 2), (0.75, 2)] means:
    #   - 2 frames at 25% speed
    #   - 2 frames at 50% speed  
    #   - 2 frames at 75% speed
    #   - then full speed
    # Empty list [] = immediate full speed after pause
    acceleration_ramp: list = None  # Set in __post_init__ if None
    
    # ─────────────────────────────────────────────────────────────────────────
    # DEBUG OUTPUT OPTIONS
    # ─────────────────────────────────────────────────────────────────────────
    debug_output: bool = False       # Generate debug videos with overlay?
    debug_output_dir: str = "debug"  # Subdirectory for debug videos
    draw_crop_window: bool = True    # Draw rectangle showing crop window?
    
    def __post_init__(self):
        """
        Called automatically after dataclass initialization.
        Sets default value for mutable fields (lists can't have default values
        in dataclass fields directly due to Python's mutable default gotcha).
        """
        if self.acceleration_ramp is None:
            # Default: gradual acceleration over 2 frames
            self.acceleration_ramp = [(0.25, 1), (0.5, 1)]


# ================================================================================
# CROP WINDOW CLASS
# ================================================================================

class CropWindow:
    """
    Manages the moving crop window that extracts a region from each frame.
    
    This class handles:
    1. Calculating crop dimensions based on FOV scale
    2. Tracking current position of crop window center
    3. Moving the window each frame (with pause-bounce at edges)
    4. Extracting the cropped region from frames
    
    COORDINATE SYSTEM:
    ------------------
    - Origin (0,0) is TOP-LEFT of frame
    - X increases rightward
    - Y increases downward
    - center_x/center_y track the CENTER of the crop window
    
    MOVEMENT BOUNDARIES:
    --------------------
    The crop window center can move between:
    - min_x: crop_width / 2 (leftmost position)
    - max_x: frame_width - crop_width / 2 (rightmost position)
    
    This ensures the crop window never extends outside the frame.
    
    STATE MACHINE FOR PAUSE-BOUNCE:
    -------------------------------
    1. MOVING: Normal movement at full or accelerated speed
       → If hit boundary: transition to PAUSED
    
    2. PAUSED: Stationary at boundary for pause_frames
       → After pause ends: transition to ACCELERATING (if ramp defined)
       → Or transition to MOVING (if no ramp)
    
    3. ACCELERATING: Moving at reduced speed, gradually increasing
       → After all ramp steps complete: transition to MOVING
    """
    
    def __init__(self, frame_width: int, frame_height: int, config: FOVStabilizerConfig):
        """
        Initialize crop window for a video with given dimensions.
        
        Args:
            frame_width: Width of source video frames in pixels
            frame_height: Height of source video frames in pixels
            config: Configuration parameters for stabilization
        """
        # Store references
        self.frame_w = frame_width
        self.frame_h = frame_height
        self.config = config
        
        # ─────────────────────────────────────────────────────────────────────
        # CALCULATE CROP DIMENSIONS
        # ─────────────────────────────────────────────────────────────────────
        # Apply FOV scale to get crop size
        # Use integer division by 2 then multiply by 2 to ensure EVEN dimensions
        # (many video codecs require even width/height)
        self.crop_w = int(frame_width * config.fov_scale_x) // 2 * 2
        self.crop_h = int(frame_height * config.fov_scale_y) // 2 * 2
        
        # Output size equals crop size (no additional scaling)
        self.output_w = self.crop_w
        self.output_h = self.crop_h
        
        # ─────────────────────────────────────────────────────────────────────
        # CALCULATE MOVEMENT BOUNDARIES
        # ─────────────────────────────────────────────────────────────────────
        # The crop window center must stay far enough from edges
        # so the entire crop rectangle fits within the frame
        self.min_x = self.crop_w // 2                    # Leftmost center position
        self.max_x = frame_width - self.crop_w // 2     # Rightmost center position
        self.center_y = frame_height // 2               # Fixed vertical center
        
        # ─────────────────────────────────────────────────────────────────────
        # SET INITIAL POSITION
        # ─────────────────────────────────────────────────────────────────────
        # Map start_x (0.0-1.0) to actual pixel position within valid range
        # start_x=0.0 → min_x, start_x=1.0 → max_x
        self.start_center_x = self.min_x + (self.max_x - self.min_x) * config.start_x
        self.center_x = self.start_center_x  # Current position
        
        # ─────────────────────────────────────────────────────────────────────
        # SET MOVEMENT PARAMETERS
        # ─────────────────────────────────────────────────────────────────────
        # dx: base movement per frame (positive=right, negative=left)
        # direction_x: current direction multiplier (+1 or -1)
        # Actual movement = dx * direction_x * speed_multiplier
        if config.movement_direction == MovementDirection.RIGHT:
            self.dx = config.movement_speed   # Positive = rightward
        else:
            self.dx = -config.movement_speed  # Negative = leftward
        
        self.direction_x = 1.0  # Start moving in configured direction
        
        # ─────────────────────────────────────────────────────────────────────
        # INITIALIZE STATE MACHINE VARIABLES
        # ─────────────────────────────────────────────────────────────────────
        self.pause_counter = 0       # Frames remaining in pause
        self.is_paused = False       # Currently paused at boundary?
        self.is_accelerating = False # Currently in acceleration ramp?
        self.accel_step = 0          # Current step in acceleration_ramp list
        self.accel_frame_counter = 0 # Frames remaining in current accel step
        
        # Print configuration summary for debugging
        print(f"  Frame: {frame_width}x{frame_height}, Crop: {self.crop_w}x{self.crop_h}")
        print(f"  Start: {self.start_center_x:.0f}, Range: {self.min_x}-{self.max_x}, Speed: {self.dx:.1f} px/frame")
    
    def update(self):
        """
        Update crop window position for the next frame.
        
        Implements pause-bounce behavior:
        1. If paused: decrement counter, start acceleration when done
        2. If accelerating: apply speed multiplier, advance through ramp
        3. If moving: check boundaries, reverse direction if hit edge
        
        This method should be called AFTER extracting the crop for each frame,
        so the position update takes effect on the NEXT frame.
        """
        
        # ─────────────────────────────────────────────────────────────────────
        # STATE: PAUSED
        # ─────────────────────────────────────────────────────────────────────
        if self.is_paused:
            # Count down pause frames
            self.pause_counter -= 1
            
            if self.pause_counter <= 0:
                # Pause complete - transition to accelerating or moving
                self.is_paused = False
                
                if self.config.acceleration_ramp:
                    # Start acceleration ramp
                    self.is_accelerating = True
                    self.accel_step = 0
                    self.accel_frame_counter = self.config.acceleration_ramp[0][1]
                # else: go directly to full speed movement
            
            # Stay at current position during pause
            return
        
        # ─────────────────────────────────────────────────────────────────────
        # CALCULATE SPEED MULTIPLIER
        # ─────────────────────────────────────────────────────────────────────
        speed_mult = 1.0  # Default: full speed
        
        if self.is_accelerating:
            # Get current acceleration step's speed multiplier
            speed_mult, _ = self.config.acceleration_ramp[self.accel_step]
            
            # Count down frames in this acceleration step
            self.accel_frame_counter -= 1
            
            if self.accel_frame_counter <= 0:
                # Move to next acceleration step
                self.accel_step += 1
                
                if self.accel_step >= len(self.config.acceleration_ramp):
                    # Acceleration complete - back to full speed
                    self.is_accelerating = False
                else:
                    # Load next step's frame count
                    self.accel_frame_counter = self.config.acceleration_ramp[self.accel_step][1]
        
        # ─────────────────────────────────────────────────────────────────────
        # CALCULATE NEW POSITION
        # ─────────────────────────────────────────────────────────────────────
        # Movement = base_speed * direction * acceleration_multiplier
        new_x = self.center_x + self.dx * self.direction_x * speed_mult
        
        # ─────────────────────────────────────────────────────────────────────
        # CHECK BOUNDARY COLLISION
        # ─────────────────────────────────────────────────────────────────────
        if new_x < self.min_x or new_x > self.max_x:
            # Hit boundary - reverse direction and start pause
            self.direction_x *= -1          # Reverse direction
            self.is_paused = True           # Enter pause state
            self.is_accelerating = False    # Cancel any acceleration
            self.pause_counter = self.config.pause_frames  # Set pause duration
            
            # Clamp position to boundary (don't let it go outside)
            self.center_x = np.clip(new_x, self.min_x, self.max_x)
        else:
            # Normal movement - update position
            self.center_x = new_x
    
    def get_crop_region(self) -> Tuple[int, int, int, int]:
        """
        Get the current crop rectangle coordinates.
        
        Returns:
            Tuple of (x1, y1, x2, y2) where:
            - (x1, y1) is top-left corner
            - (x2, y2) is bottom-right corner (exclusive)
            
        These coordinates can be used directly for array slicing:
            cropped = frame[y1:y2, x1:x2]
        """
        # Calculate top-left corner from center
        x1 = max(0, int(self.center_x - self.crop_w // 2))
        y1 = max(0, int(self.center_y - self.crop_h // 2))
        
        # Bottom-right is top-left plus dimensions
        x2 = x1 + self.crop_w
        y2 = y1 + self.crop_h
        
        return x1, y1, x2, y2
    
    def extract_crop(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract the current crop region from a video frame.
        
        Args:
            frame: Input frame as numpy array (BGR format from OpenCV)
                   Shape: (height, width, 3)
        
        Returns:
            Cropped frame as numpy array
            Shape: (crop_h, crop_w, 3)
        """
        x1, y1, x2, y2 = self.get_crop_region()
        
        # Slice the frame array and make a copy
        # (copy ensures we don't hold reference to original frame)
        return frame[y1:y2, x1:x2].copy()


# ================================================================================
# VIDEO PROCESSING FUNCTION
# ================================================================================

def process_video_fov(
    input_video: str,
    output_video: str,
    config: FOVStabilizerConfig,
    debug_video: Optional[str] = None
) -> dict:
    """
    Process a single video with the moving crop window stabilization.
    
    This function:
    1. Opens the input video
    2. Creates output video writer(s)
    3. For each frame:
       a. Extract crop at current window position
       b. Write cropped frame to output
       c. Optionally write debug frame with overlay
       d. Update crop window position for next frame
    4. Returns statistics about the processing
    
    Args:
        input_video: Path to source video file
        output_video: Path for stabilized output video
        config: FOVStabilizerConfig with processing parameters
        debug_video: Optional path for debug video (shows crop window overlay)
    
    Returns:
        Dictionary with statistics:
        - total_frames: Number of frames processed
        - output_size: Output resolution as "WxH" string
        - total_movement_x: Net horizontal movement of crop window
    
    Raises:
        ValueError: If video cannot be opened or output cannot be created
    """
    
    # ─────────────────────────────────────────────────────────────────────────
    # OPEN INPUT VIDEO
    # ─────────────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_video}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # Default to 30 if unavailable
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"  Input: {frame_w}x{frame_h} @ {fps:.2f} FPS, {n_frames} frames")
    
    # ─────────────────────────────────────────────────────────────────────────
    # INITIALIZE CROP WINDOW
    # ─────────────────────────────────────────────────────────────────────────
    crop_window = CropWindow(frame_w, frame_h, config)
    
    # ─────────────────────────────────────────────────────────────────────────
    # CREATE OUTPUT VIDEO WRITER(S)
    # ─────────────────────────────────────────────────────────────────────────
    # Use mp4v codec for MP4 files (widely compatible)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    
    # Main output: stabilized video (cropped size)
    writer = cv2.VideoWriter(
        output_video, 
        fourcc, 
        fps, 
        (crop_window.output_w, crop_window.output_h)
    )
    
    # Debug output: original size with overlay showing crop window
    debug_writer = None
    if debug_video:
        debug_writer = cv2.VideoWriter(
            debug_video, 
            fourcc, 
            fps, 
            (frame_w, frame_h)
        )
    
    if not writer.isOpened():
        raise ValueError(f"Cannot create output video: {output_video}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # PROCESS FRAMES
    # ─────────────────────────────────────────────────────────────────────────
    frame_idx = 0
    positions = []  # Track positions for statistics
    
    while True:
        # Read next frame
        ret, frame = cap.read()
        if not ret:
            break  # End of video
        
        # Record current position for statistics
        positions.append(crop_window.center_x)
        
        # Extract and write stabilized crop
        writer.write(crop_window.extract_crop(frame))
        
        # ─────────────────────────────────────────────────────────────────────
        # CREATE DEBUG FRAME (if enabled)
        # ─────────────────────────────────────────────────────────────────────
        if debug_writer and config.draw_crop_window:
            # Copy frame to avoid modifying original
            debug_frame = frame.copy()
            
            # Get crop region coordinates
            x1, y1, x2, y2 = crop_window.get_crop_region()
            
            # Draw green rectangle around crop region
            cv2.rectangle(debug_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            
            # Draw red circle at crop window center
            cx = int(crop_window.center_x)
            cv2.circle(debug_frame, (cx, crop_window.center_y), 8, (0, 0, 255), -1)
            
            # Draw magenta arrow showing movement direction
            # Arrow length = 50 pixels, direction based on current direction_x
            arrow_end = int(cx + crop_window.dx * crop_window.direction_x * 50 / abs(crop_window.dx))
            cv2.arrowedLine(
                debug_frame, 
                (cx, crop_window.center_y),      # Start at center
                (arrow_end, crop_window.center_y),  # End point
                (255, 0, 255),  # Magenta color
                3              # Line thickness
            )
            
            # Draw text overlay with frame info
            cv2.putText(
                debug_frame, 
                f"Frame: {frame_idx}/{n_frames} Pos: {cx}", 
                (10, 30),  # Position
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.8,       # Font scale
                (0, 255, 0),  # Green color
                2          # Thickness
            )
            
            debug_writer.write(debug_frame)
        
        # ─────────────────────────────────────────────────────────────────────
        # UPDATE FOR NEXT FRAME
        # ─────────────────────────────────────────────────────────────────────
        crop_window.update()
        frame_idx += 1
        
        # Progress indicator every 100 frames
        if frame_idx % 100 == 0:
            print(f"    Processed {frame_idx}/{n_frames} frames...")
    
    # ─────────────────────────────────────────────────────────────────────────
    # CLEANUP
    # ─────────────────────────────────────────────────────────────────────────
    cap.release()
    writer.release()
    if debug_writer:
        debug_writer.release()
    
    # ─────────────────────────────────────────────────────────────────────────
    # RETURN STATISTICS
    # ─────────────────────────────────────────────────────────────────────────
    return {
        "total_frames": frame_idx,
        "output_size": f"{crop_window.output_w}x{crop_window.output_h}",
        "total_movement_x": float(positions[-1] - positions[0]) if positions else 0,
    }


# ================================================================================
# BATCH PROCESSING FUNCTIONS
# ================================================================================

def get_video_files(input_path: str) -> List[str]:
    """
    Find all video files in a directory (recursive search).
    
    Searches for common video formats: .mp4, .avi, .mov, .mkv, .webm
    
    Args:
        input_path: Path to search. Can be:
            - A single file path (returns list with just that file)
            - A directory path (returns all videos in it and subdirectories)
    
    Returns:
        Sorted list of absolute paths to video files found
    """
    # If it's a single file, just return it
    if os.path.isfile(input_path):
        return [input_path]
    
    # Define recognized video extensions
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    
    # Walk directory tree and collect video files
    files = []
    for root, _, filenames in os.walk(input_path):
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext in video_extensions:
                files.append(os.path.join(root, filename))
    
    # Return sorted for consistent ordering
    return sorted(files)


def process_videos(
    front_config: Optional[FOVStabilizerConfig] = None,
    back_config: Optional[FOVStabilizerConfig] = None
) -> dict:
    """
    Process all videos in the front/ and back/ subdirectories.
    
    This function handles batch processing for the dual-camera setup:
    - Looks for videos in {input_path}/front/ and {input_path}/back/
    - Applies front_config to front videos, back_config to back videos
    - Outputs to {output_dir}/front/ and {output_dir}/back/
    - Optionally generates debug videos in {output_dir}/debug_fov/{front,back}/
    
    Args:
        front_config: Configuration for front camera videos
        back_config: Configuration for back camera videos
    
    Returns:
        Dictionary mapping video names to their processing results
        Each result contains: status, total_frames, output_size, total_movement_x
    """
    # Use defaults if not provided
    front_config = front_config or FOVStabilizerConfig()
    back_config = back_config or FOVStabilizerConfig()
    
    # ─────────────────────────────────────────────────────────────────────────
    # CREATE OUTPUT DIRECTORIES
    # ─────────────────────────────────────────────────────────────────────────
    for subdir in ["front", "back"]:
        # Main output directories
        os.makedirs(os.path.join(front_config.output_dir, subdir), exist_ok=True)
        
        # Debug output directories (if debug enabled)
        if front_config.debug_output:
            os.makedirs(
                os.path.join(front_config.output_dir, front_config.debug_output_dir, subdir), 
                exist_ok=True
            )
    
    # ─────────────────────────────────────────────────────────────────────────
    # FIND INPUT VIDEOS
    # ─────────────────────────────────────────────────────────────────────────
    front_videos = get_video_files(os.path.join(front_config.input_path, "front"))
    back_videos = get_video_files(os.path.join(front_config.input_path, "back"))
    
    if not front_videos and not back_videos:
        print(f"No videos found in {front_config.input_path}")
        return {}
    
    # ─────────────────────────────────────────────────────────────────────────
    # PRINT PROCESSING SUMMARY
    # ─────────────────────────────────────────────────────────────────────────
    print("=" * 60)
    print("FOV Processing with Moving Crop Window")
    print(f"Front: {len(front_videos)} videos, Back: {len(back_videos)} videos")
    print("=" * 60)
    
    results = {}
    
    # ─────────────────────────────────────────────────────────────────────────
    # PROCESS EACH CATEGORY
    # ─────────────────────────────────────────────────────────────────────────
    # Iterate over (category_name, video_list, config) tuples
    for category, videos, config in [
        ("front", front_videos, front_config), 
        ("back", back_videos, back_config)
    ]:
        for idx, video_path in enumerate(videos, 1):
            # Generate output paths
            video_name = os.path.basename(video_path)
            output_path = os.path.join(
                front_config.output_dir, 
                category, 
                f"{category}_{idx}.mp4"
            )
            
            # Debug path (only if debug enabled)
            debug_path = None
            if front_config.debug_output:
                debug_path = os.path.join(
                    front_config.output_dir, 
                    front_config.debug_output_dir, 
                    category, 
                    f"debug_{category}_{idx}.mp4"
                )
            
            print(f"\n[{category.upper()}] {video_name} -> {category}_{idx}.mp4")
            
            # Process video
            try:
                stats = process_video_fov(video_path, output_path, config, debug_path)
                results[video_name] = {"status": "success", **stats}
                print(f"  ✓ {stats['total_frames']} frames, Movement: {stats['total_movement_x']:.0f}px")
            except Exception as e:
                results[video_name] = {"status": "error", "error": str(e)}
                print(f"  ✗ Error: {e}")
    
    # ─────────────────────────────────────────────────────────────────────────
    # FINAL SUMMARY
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)
    
    return results


# ================================================================================
# MAIN EXECUTION
# ================================================================================

if __name__ == "__main__":
    """
    Standalone execution for the LoopingView project.
    
    Processes videos from outputs/sep_videos/front and outputs/sep_videos/back
    with separate configurations for each camera direction.
    
    FRONT CAMERA CONFIGURATION:
    - FOV: 70% width (0.7), 100% height (1.0)
    - Starts at LEFT edge (0.0), moves RIGHT
    - Speed: 37 pixels/frame
    - Pause: 6 frames at edges
    - Acceleration: 65% for 10 frames, 85% for 10 frames, then full speed
    
    BACK CAMERA CONFIGURATION:
    - FOV: 80% width (0.8), 100% height (1.0)
    - Starts at 70% from left (0.70), moves LEFT
    - Speed: 37 pixels/frame
    - Pause: 6 frames at edges
    - Acceleration: 65% for 20 frames, then full speed
    """
    
    # ─────────────────────────────────────────────────────────────────────────
    # FRONT CAMERA CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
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
        
        # Pause 6 frames at edges, then accelerate gradually
        pause_frames=4,
        acceleration_ramp=[(0.65, 10), (0.85, 10)],
        
        # Enable debug output
        debug_output=True,
        draw_crop_window=True,
    )
    
    # ─────────────────────────────────────────────────────────────────────────
    # BACK CAMERA CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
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
    
    # ─────────────────────────────────────────────────────────────────────────
    # RUN PROCESSING
    # ─────────────────────────────────────────────────────────────────────────
    process_videos(front_config, back_config)
