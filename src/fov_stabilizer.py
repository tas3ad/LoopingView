#!/usr/bin/env python3
"""
FOV-based Video Processing with Moving Crop Window

============================================================
CONCEPT:
Reduce the Field of View by cropping into the video, then move
the crop window across the frame at a configurable speed and
direction.

Use cases:
- Counter camera rotation by moving crop opposite to rotation
- Create panning effects
- Follow subjects that move predictably

============================================================
ARCHITECTURE:

    Original Frame (e.g., 1920x1080)
    ┌─────────────────────────────────┐
    │                                 │
    │    ┌───────────────┐            │
    │    │  Crop Window  │ ← Moves at │
    │    │  (reduced FOV)│   constant │
    │    └───────────────┘   speed    │
    │                                 │
    └─────────────────────────────────┘

The crop window moves linearly based on configured speed
and direction parameters.

============================================================
"""

import cv2
import numpy as np
import os
from dataclasses import dataclass
from typing import Optional, Tuple, List
from enum import Enum


# ============================================================
# CONFIGURATION
# ============================================================

class MovementDirection(Enum):
    """Predefined movement directions."""
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"
    LEFT_UP = "left_up"
    LEFT_DOWN = "left_down"
    RIGHT_UP = "right_up"
    RIGHT_DOWN = "right_down"
    CUSTOM = "custom"  # Use custom dx_per_frame, dy_per_frame


@dataclass
class FOVStabilizerConfig:
    """
    Configuration for FOV-based video processing with moving crop window.
    
    Key parameters:
    - fov_scale: How much to crop (smaller = more room to move)
    - movement_speed: How fast the crop window moves (pixels per frame)
    - movement_direction: Which direction to move
    """
    
    # ============================================================
    # INPUT/OUTPUT
    # ============================================================
    input_path: str = "outputs/sep_videos"
    output_dir: str = "outputs/stabilized_videos"
    
    # ============================================================
    # FOV REDUCTION
    # ============================================================
    # fov_scale_x: How much of the original WIDTH to keep (0.0 - 1.0)
    # fov_scale_y: How much of the original HEIGHT to keep (0.0 - 1.0)
    #
    # Example: fov_scale_x = 0.6, fov_scale_y = 0.8 means:
    # - Output is 60% of original width, 80% of original height
    # - Crop window can move 20% horizontally, 10% vertically
    #
    # Trade-off: Smaller = more room to move, but lower resolution
    # ============================================================
    fov_scale_x: float = 0.6  # Horizontal scale (width)
    fov_scale_y: float = 0.6  # Vertical scale (height)
    
    # ============================================================
    # START POSITION
    # ============================================================
    # Where should the crop window start?
    # Values are relative (0.0 - 1.0):
    # - (0.5, 0.5) = center of frame (default)
    # - (0.0, 0.5) = left edge, vertical center
    # - (1.0, 0.5) = right edge, vertical center
    # - (0.5, 0.0) = top edge, horizontal center
    # - (0.5, 1.0) = bottom edge, horizontal center
    #
    # Note: The actual start position is clamped so the crop
    # window stays within frame bounds.
    # ============================================================
    start_x: float = 0.5
    start_y: float = 0.5
    
    # ============================================================
    # MOVEMENT PARAMETERS
    # ============================================================
    # movement_direction: Predefined direction or CUSTOM
    #
    # movement_speed: Speed in pixels per frame
    # - Positive values move in the direction specified
    # - Higher = faster movement
    #
    # For 30 FPS video moving across ~40% of 1920px frame:
    # - Slow: 1-2 px/frame (~25-50 seconds to cross)
    # - Medium: 3-5 px/frame (~10-17 seconds to cross)
    # - Fast: 8-15 px/frame (~3-6 seconds to cross)
    # ============================================================
    movement_direction: MovementDirection = MovementDirection.RIGHT
    movement_speed: float = 3.0  # pixels per frame
    
    # ============================================================
    # CUSTOM MOVEMENT (only used when direction = CUSTOM)
    # ============================================================
    # dx_per_frame: Horizontal movement per frame (+ = right, - = left)
    # dy_per_frame: Vertical movement per frame (+ = down, - = up)
    # ============================================================
    dx_per_frame: float = 0.0
    dy_per_frame: float = 0.0
    
    # ============================================================
    # BOUNDARY BEHAVIOR
    # ============================================================
    # What happens when crop window reaches the edge?
    # - "stop": Stop moving, stay at edge permanently
    # - "bounce": Reverse direction immediately
    # - "wrap": Jump to opposite edge (for looping)
    # - "pause_bounce": Stop at edge for pause_frames, then bounce
    # ============================================================
    boundary_behavior: str = "stop"
    
    # ============================================================
    # PAUSE DURATION (only for "pause_bounce" behavior)
    # ============================================================
    # How many frames to pause at the boundary before bouncing
    # Example: At 30 FPS, pause_frames=30 means 1 second pause
    # ============================================================
    pause_frames: int = 30
    
    # ============================================================
    # ACCELERATION RAMP (only for "pause_bounce" behavior)
    # ============================================================
    # After pause ends, gradually increase speed before reaching full speed.
    # List of (speed_multiplier, num_frames) tuples.
    #
    # Example: [(0.25, 1), (0.5, 1), (0.75, 1)]
    # - Frame 1 after pause: 25% speed
    # - Frame 2 after pause: 50% speed  
    # - Frame 3 after pause: 75% speed
    # - Frame 4+: 100% speed (normal)
    #
    # Set to empty list [] for immediate full speed after pause.
    # ============================================================
    acceleration_ramp: list = None  # Default set in __post_init__
    
    def __post_init__(self):
        """Set default values for mutable fields."""
        if self.acceleration_ramp is None:
            self.acceleration_ramp = [(0.25, 1), (0.5, 1)]
    
    # ============================================================
    # OUTPUT OPTIONS
    # ============================================================
    # output_scale: Additional scaling of the output
    # - 1.0 = crop window size
    # - 0.5 = half of crop window (further reduction)
    output_scale: float = 1.0
    
    # ============================================================
    # DEBUG
    # ============================================================
    debug_output: bool = True
    debug_output_dir: str = "debug_fov"
    
    # Draw crop window on debug video
    draw_crop_window: bool = True
    
    # File filter (None = all videos)
    file_filter: Optional[str] = None


# ============================================================
# CROP WINDOW WITH LINEAR MOVEMENT
# ============================================================

class CropWindow:
    """
    Manages the crop window that moves linearly across the frame.
    
    The crop window:
    - Has fixed size (determined by fov_scale)
    - Moves at constant speed in configured direction
    - Handles boundary conditions (stop, bounce, wrap)
    """
    
    def __init__(
        self, 
        frame_width: int, 
        frame_height: int, 
        config: FOVStabilizerConfig
    ):
        self.frame_w = frame_width
        self.frame_h = frame_height
        self.config = config
        
        # Calculate crop size (independent width/height scaling)
        self.crop_w = int(frame_width * config.fov_scale_x)
        self.crop_h = int(frame_height * config.fov_scale_y)
        
        # Ensure even dimensions (for video codec compatibility)
        self.crop_w = self.crop_w - (self.crop_w % 2)
        self.crop_h = self.crop_h - (self.crop_h % 2)
        
        # Calculate output size
        self.output_w = int(self.crop_w * config.output_scale)
        self.output_h = int(self.crop_h * config.output_scale)
        self.output_w = self.output_w - (self.output_w % 2)
        self.output_h = self.output_h - (self.output_h % 2)
        
        # Movement boundaries (crop window center can move within this range)
        self.min_x = self.crop_w // 2
        self.max_x = frame_width - self.crop_w // 2
        self.min_y = self.crop_h // 2
        self.max_y = frame_height - self.crop_h // 2
        
        # Calculate start position
        # Map start_x/start_y (0-1) to valid range
        self.start_center_x = self.min_x + (self.max_x - self.min_x) * config.start_x
        self.start_center_y = self.min_y + (self.max_y - self.min_y) * config.start_y
        
        # Current position
        self.center_x = self.start_center_x
        self.center_y = self.start_center_y
        
        # Movement per frame
        self.dx, self.dy = self._calculate_movement()
        
        # For bounce behavior
        self.direction_x = 1.0
        self.direction_y = 1.0
        
        # For pause_bounce behavior
        self.pause_counter = 0
        self.is_paused = False
        
        # For acceleration ramp after pause
        self.is_accelerating = False
        self.accel_step = 0  # Current step in acceleration ramp
        self.accel_frame_counter = 0  # Frames remaining in current step
        
        print(f"  Frame size: {frame_width}x{frame_height}")
        print(f"  Crop window: {self.crop_w}x{self.crop_h}")
        print(f"  Output size: {self.output_w}x{self.output_h}")
        print(f"  Start position: ({self.start_center_x:.0f}, {self.start_center_y:.0f})")
        print(f"  Movement: ({self.dx:.2f}, {self.dy:.2f}) px/frame")
        print(f"  Valid range X: {self.min_x} - {self.max_x}")
        print(f"  Valid range Y: {self.min_y} - {self.max_y}")
    
    def _calculate_movement(self) -> Tuple[float, float]:
        """Calculate dx, dy per frame based on direction and speed."""
        direction = self.config.movement_direction
        speed = self.config.movement_speed
        
        if direction == MovementDirection.CUSTOM:
            return self.config.dx_per_frame, self.config.dy_per_frame
        
        elif direction == MovementDirection.LEFT:
            return -speed, 0.0
        elif direction == MovementDirection.RIGHT:
            return speed, 0.0
        elif direction == MovementDirection.UP:
            return 0.0, -speed
        elif direction == MovementDirection.DOWN:
            return 0.0, speed
        elif direction == MovementDirection.LEFT_UP:
            return -speed * 0.707, -speed * 0.707  # 45°
        elif direction == MovementDirection.LEFT_DOWN:
            return -speed * 0.707, speed * 0.707
        elif direction == MovementDirection.RIGHT_UP:
            return speed * 0.707, -speed * 0.707
        elif direction == MovementDirection.RIGHT_DOWN:
            return speed * 0.707, speed * 0.707
        
        return 0.0, 0.0
    
    def reset(self):
        """Reset to start position."""
        self.center_x = self.start_center_x
        self.center_y = self.start_center_y
        self.direction_x = 1.0
        self.direction_y = 1.0
        self.pause_counter = 0
        self.is_paused = False
        self.is_accelerating = False
        self.accel_step = 0
        self.accel_frame_counter = 0
    
    def update(self):
        """Update crop window position for next frame."""
        # Calculate new position
        new_x = self.center_x + self.dx * self.direction_x
        new_y = self.center_y + self.dy * self.direction_y
        
        # Handle boundaries
        behavior = self.config.boundary_behavior
        
        if behavior == "stop":
            # Clamp to boundaries
            self.center_x = np.clip(new_x, self.min_x, self.max_x)
            self.center_y = np.clip(new_y, self.min_y, self.max_y)
            
        elif behavior == "bounce":
            # Bounce off boundaries
            if new_x < self.min_x or new_x > self.max_x:
                self.direction_x *= -1
                new_x = self.center_x + self.dx * self.direction_x
            if new_y < self.min_y or new_y > self.max_y:
                self.direction_y *= -1
                new_y = self.center_y + self.dy * self.direction_y
            self.center_x = np.clip(new_x, self.min_x, self.max_x)
            self.center_y = np.clip(new_y, self.min_y, self.max_y)
            
        elif behavior == "wrap":
            # Wrap around
            if new_x < self.min_x:
                new_x = self.max_x
            elif new_x > self.max_x:
                new_x = self.min_x
            if new_y < self.min_y:
                new_y = self.max_y
            elif new_y > self.max_y:
                new_y = self.min_y
            self.center_x = new_x
            self.center_y = new_y
        
        elif behavior == "pause_bounce":
            # Pause at boundary for a while, then bounce with acceleration ramp
            if self.is_paused:
                # Currently paused - count down
                self.pause_counter -= 1
                if self.pause_counter <= 0:
                    # Pause finished - start acceleration ramp
                    self.is_paused = False
                    if self.config.acceleration_ramp:
                        self.is_accelerating = True
                        self.accel_step = 0
                        self.accel_frame_counter = self.config.acceleration_ramp[0][1]
                # Stay at current position during pause
                
            elif self.is_accelerating:
                # In acceleration phase - apply speed multiplier
                speed_mult, _ = self.config.acceleration_ramp[self.accel_step]
                accel_new_x = self.center_x + self.dx * self.direction_x * speed_mult
                accel_new_y = self.center_y + self.dy * self.direction_y * speed_mult
                
                # Check if we hit boundary during acceleration (unlikely but handle it)
                if accel_new_x < self.min_x or accel_new_x > self.max_x or \
                   accel_new_y < self.min_y or accel_new_y > self.max_y:
                    # Hit boundary - restart pause
                    if accel_new_x < self.min_x or accel_new_x > self.max_x:
                        self.direction_x *= -1
                    if accel_new_y < self.min_y or accel_new_y > self.max_y:
                        self.direction_y *= -1
                    self.is_accelerating = False
                    self.is_paused = True
                    self.pause_counter = self.config.pause_frames
                    self.center_x = np.clip(accel_new_x, self.min_x, self.max_x)
                    self.center_y = np.clip(accel_new_y, self.min_y, self.max_y)
                else:
                    self.center_x = accel_new_x
                    self.center_y = accel_new_y
                
                # Update acceleration step
                self.accel_frame_counter -= 1
                if self.accel_frame_counter <= 0:
                    self.accel_step += 1
                    if self.accel_step >= len(self.config.acceleration_ramp):
                        # Acceleration complete - back to normal speed
                        self.is_accelerating = False
                    else:
                        # Move to next acceleration step
                        self.accel_frame_counter = self.config.acceleration_ramp[self.accel_step][1]
            
            else:
                # Normal movement (not paused, not accelerating)
                # Check if we hit a boundary
                hit_boundary = False
                if new_x < self.min_x or new_x > self.max_x:
                    self.direction_x *= -1
                    hit_boundary = True
                if new_y < self.min_y or new_y > self.max_y:
                    self.direction_y *= -1
                    hit_boundary = True
                
                if hit_boundary:
                    # Start pause
                    self.is_paused = True
                    self.pause_counter = self.config.pause_frames
                    # Clamp to boundary
                    self.center_x = np.clip(new_x, self.min_x, self.max_x)
                    self.center_y = np.clip(new_y, self.min_y, self.max_y)
                else:
                    # Normal movement
                    self.center_x = new_x
                    self.center_y = new_y
        
        else:
            # Default: stop
            self.center_x = np.clip(new_x, self.min_x, self.max_x)
            self.center_y = np.clip(new_y, self.min_y, self.max_y)
    
    def get_crop_region(self) -> Tuple[int, int, int, int]:
        """
        Get current crop rectangle.
        
        Returns:
            (x1, y1, x2, y2): Crop rectangle
        """
        x1 = int(self.center_x - self.crop_w // 2)
        y1 = int(self.center_y - self.crop_h // 2)
        x2 = x1 + self.crop_w
        y2 = y1 + self.crop_h
        
        # Ensure within bounds (safety check)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(self.frame_w, x2)
        y2 = min(self.frame_h, y2)
        
        return x1, y1, x2, y2
    
    def extract_crop(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract the current crop from the frame.
        
        Args:
            frame: Input frame (BGR)
        
        Returns:
            Cropped and optionally resized frame
        """
        x1, y1, x2, y2 = self.get_crop_region()
        cropped = frame[y1:y2, x1:x2].copy()
        
        # Resize if output scale is different
        if self.output_w != self.crop_w or self.output_h != self.crop_h:
            cropped = cv2.resize(cropped, (self.output_w, self.output_h))
        
        return cropped


# ============================================================
# MAIN PROCESSING FUNCTION
# ============================================================

def process_video_fov(
    input_video: str,
    output_video: str,
    config: FOVStabilizerConfig,
    debug_video: Optional[str] = None
) -> dict:
    """
    Process video with moving crop window.
    
    Algorithm:
    ----------
    For each frame:
    1. Extract crop at current window position
    2. Write to output
    3. Update window position for next frame
    
    Args:
        input_video: Path to input video
        output_video: Path for output video
        config: Configuration
        debug_video: Optional path for debug video with overlays
    
    Returns:
        Dict with statistics
    """
    # Open video
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_video}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if fps <= 0:
        fps = 30.0
    
    print(f"  Input: {frame_w}x{frame_h} @ {fps:.2f} FPS, {n_frames} frames")
    
    # Initialize crop window
    crop_window = CropWindow(frame_w, frame_h, config)
    
    # Create output writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        output_video, fourcc, fps,
        (crop_window.output_w, crop_window.output_h)
    )
    
    debug_writer = None
    if debug_video:
        debug_writer = cv2.VideoWriter(
            debug_video, fourcc, fps,
            (frame_w, frame_h)
        )
    
    if not writer.isOpened():
        raise ValueError(f"Cannot create output video: {output_video}")
    
    # Process frames
    frame_idx = 0
    position_data = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Store current position for stats
        position_data.append((crop_window.center_x, crop_window.center_y))
        
        # Extract crop at current position
        cropped = crop_window.extract_crop(frame)
        writer.write(cropped)
        
        # Debug output
        if debug_writer:
            debug_frame = frame.copy()
            
            # Draw crop window
            if config.draw_crop_window:
                x1, y1, x2, y2 = crop_window.get_crop_region()
                cv2.rectangle(debug_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                
                # Draw center point
                cx, cy = int(crop_window.center_x), int(crop_window.center_y)
                cv2.circle(debug_frame, (cx, cy), 8, (0, 0, 255), -1)
                
                # Draw movement direction arrow
                arrow_len = 50
                ax = int(cx + crop_window.dx * crop_window.direction_x * arrow_len / max(abs(crop_window.dx), 0.1))
                ay = int(cy + crop_window.dy * crop_window.direction_y * arrow_len / max(abs(crop_window.dy), 0.1))
                if crop_window.dx != 0 or crop_window.dy != 0:
                    cv2.arrowedLine(debug_frame, (cx, cy), (ax, ay), (255, 0, 255), 3)
            
            # Draw info text
            info_text = [
                f"Frame: {frame_idx}/{n_frames}",
                f"Position: ({crop_window.center_x:.0f}, {crop_window.center_y:.0f})",
                f"Speed: ({crop_window.dx:.1f}, {crop_window.dy:.1f}) px/frame",
            ]
            for i, text in enumerate(info_text):
                cv2.putText(
                    debug_frame, text,
                    (10, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2
                )
            
            debug_writer.write(debug_frame)
        
        # Update position for next frame
        crop_window.update()
        
        frame_idx += 1
        
        # Progress
        if frame_idx % 100 == 0:
            print(f"    Processed {frame_idx}/{n_frames} frames...")
    
    # Cleanup
    cap.release()
    writer.release()
    if debug_writer:
        debug_writer.release()
    
    # Statistics
    position_data = np.array(position_data)
    stats = {
        "total_frames": frame_idx,
        "output_size": f"{crop_window.output_w}x{crop_window.output_h}",
        "start_position": f"({position_data[0, 0]:.0f}, {position_data[0, 1]:.0f})",
        "end_position": f"({position_data[-1, 0]:.0f}, {position_data[-1, 1]:.0f})",
        "total_movement_x": float(position_data[-1, 0] - position_data[0, 0]),
        "total_movement_y": float(position_data[-1, 1] - position_data[0, 1]),
    }
    
    return stats


# ============================================================
# BATCH PROCESSING
# ============================================================

def get_video_files(input_path: str, file_filter: Optional[str] = None) -> List[str]:
    """Find all video files in the given path (recursive)."""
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


def process_videos(
    front_config: Optional[FOVStabilizerConfig] = None,
    back_config: Optional[FOVStabilizerConfig] = None
) -> dict:
    """
    Process all videos with moving crop window.
    
    Iterates over videos in /sep_videos/front and /sep_videos/back,
    saving outputs to corresponding subfolders under output_dir.
    
    Args:
        front_config: Configuration for front videos (None = defaults)
        back_config: Configuration for back videos (None = defaults)
    
    Returns:
        Dict with results per video
    """
    # Use default configs if not provided
    if front_config is None:
        front_config = FOVStabilizerConfig()
    if back_config is None:
        back_config = FOVStabilizerConfig()
    
    # Use front_config for shared settings (input/output paths, debug)
    base_config = front_config
    
    # Create output directories for front and back
    os.makedirs(base_config.output_dir, exist_ok=True)
    front_output_dir = os.path.join(base_config.output_dir, "front")
    back_output_dir = os.path.join(base_config.output_dir, "back")
    os.makedirs(front_output_dir, exist_ok=True)
    os.makedirs(back_output_dir, exist_ok=True)
    
    if base_config.debug_output:
        debug_dir = os.path.join(base_config.output_dir, base_config.debug_output_dir)
        os.makedirs(debug_dir, exist_ok=True)
        os.makedirs(os.path.join(debug_dir, "front"), exist_ok=True)
        os.makedirs(os.path.join(debug_dir, "back"), exist_ok=True)
    
    # Find videos in both front and back subfolders
    front_input_dir = os.path.join(base_config.input_path, "front")
    back_input_dir = os.path.join(base_config.input_path, "back")
    
    front_videos = get_video_files(front_input_dir, base_config.file_filter)
    back_videos = get_video_files(back_input_dir, base_config.file_filter)
    video_files = front_videos + back_videos
    
    if not video_files:
        print(f"No video files found in: {front_input_dir} or {back_input_dir}")
        return {}
    
    print("=" * 60)
    print("FOV Processing with Moving Crop Window")
    print("=" * 60)
    print(f"Input: {base_config.input_path}")
    print(f"  Front videos: {len(front_videos)}")
    print(f"  Back videos: {len(back_videos)}")
    print(f"Output: {base_config.output_dir}")
    print("-" * 60)
    print("FRONT CONFIG:")
    print(f"  FOV Scale: X={front_config.fov_scale_x} ({front_config.fov_scale_x*100:.0f}%), Y={front_config.fov_scale_y} ({front_config.fov_scale_y*100:.0f}%)")
    print(f"  Direction: {front_config.movement_direction.value}, Speed: {front_config.movement_speed} px/frame")
    print(f"  Start: ({front_config.start_x}, {front_config.start_y}), Boundary: {front_config.boundary_behavior}")
    print("-" * 60)
    print("BACK CONFIG:")
    print(f"  FOV Scale: X={back_config.fov_scale_x} ({back_config.fov_scale_x*100:.0f}%), Y={back_config.fov_scale_y} ({back_config.fov_scale_y*100:.0f}%)")
    print(f"  Direction: {back_config.movement_direction.value}, Speed: {back_config.movement_speed} px/frame")
    print(f"  Start: ({back_config.start_x}, {back_config.start_y}), Boundary: {back_config.boundary_behavior}")
    print("-" * 60)
    print(f"Found {len(video_files)} video(s) total")
    print("=" * 60)
    
    results = {}
    
    # Track indices for front and back separately
    front_index = 1
    back_index = 1
    
    for i, video_path in enumerate(video_files):
        video_name = os.path.basename(video_path)
        print(f"\n[{i+1}/{len(video_files)}] Processing: {video_name}")
        
        # Determine if this is a front or back video based on filename
        if "front" in video_name.lower():
            # Front video
            category = "front"
            output_filename = f"front_{front_index}.mp4"
            debug_filename = f"debug_front_{front_index}.mp4"
            output_path = os.path.join(front_output_dir, output_filename)
            front_index += 1
            video_config = front_config
        elif "back" in video_name.lower():
            # Back video
            category = "back"
            output_filename = f"back_{back_index}.mp4"
            debug_filename = f"debug_back_{back_index}.mp4"
            output_path = os.path.join(back_output_dir, output_filename)
            back_index += 1
            video_config = back_config
        else:
            # Unknown category - fallback to front config
            category = "unknown"
            output_filename = f"fov_{video_name}"
            debug_filename = f"debug_{video_name}"
            output_path = os.path.join(base_config.output_dir, output_filename)
            video_config = front_config
        
        print(f"  Category: {category} -> {output_filename}")
        print(f"    Direction: {video_config.movement_direction.value}, Start X: {video_config.start_x}")
        
        debug_path = None
        if base_config.debug_output:
            if category in ["front", "back"]:
                debug_path = os.path.join(
                    base_config.output_dir, 
                    base_config.debug_output_dir,
                    category,
                    debug_filename
                )
            else:
                debug_path = os.path.join(
                    base_config.output_dir, 
                    base_config.debug_output_dir, 
                    debug_filename
                )
        
        try:
            stats = process_video_fov(
                video_path,
                output_path,
                video_config,
                debug_path
            )
            results[video_name] = {
                "status": "success",
                "category": category,
                "output": output_path,
                **stats
            }
            print(f"  ✓ Done: {stats['total_frames']} frames")
            print(f"    Output: {stats['output_size']}")
            print(f"    Movement: X={stats['total_movement_x']:.0f}px, Y={stats['total_movement_y']:.0f}px")
            
        except Exception as e:
            results[video_name] = {
                "status": "error",
                "category": category,
                "error": str(e)
            }
            print(f"  ✗ Error: {e}")
    
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print(f"Processed: {len(results)} videos")
    print(f"  Front: {front_index - 1} videos -> {front_output_dir}")
    print(f"  Back: {back_index - 1} videos -> {back_output_dir}")
    print("=" * 60)
    
    return results


# ============================================================
# STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":
    # Configuration for FRONT videos
    front_config = FOVStabilizerConfig(
        # Input/Output
        input_path="outputs/sep_videos",
        output_dir="outputs/moveless_videos",
        
        # FOV reduction
        fov_scale_x=0.7,
        fov_scale_y=1.0,
        
        # Start at left edge, move right
        start_x=0.1,
        start_y=0.5,
        movement_direction=MovementDirection.RIGHT,
        movement_speed=46.0,
        
        # Boundary behavior
        boundary_behavior="pause_bounce",
        pause_frames=2,
        acceleration_ramp=[(0.75, 6)],
        
        # Debug output
        debug_output=True,
        draw_crop_window=True,
    )
    
    # Configuration for BACK videos
    back_config = FOVStabilizerConfig(
        # Input/Output (same as front)
        input_path="outputs/sep_videos",
        output_dir="outputs/moveless_videos",
        
        # FOV reduction
        fov_scale_x=0.8,
        fov_scale_y=1.0,
        
        # Start at right edge, move left
        start_x=0.9,
        start_y=0.5,
        movement_direction=MovementDirection.LEFT,
        movement_speed=46.0,
        
        # Boundary behavior
        boundary_behavior="pause_bounce",
        pause_frames=3,
        acceleration_ramp=[(0.75, 6)],
        
        # Debug output
        debug_output=True,
        draw_crop_window=True,
    )
    
    process_videos(front_config, back_config)
