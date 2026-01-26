#!/usr/bin/env python3
"""
================================================================================
EXTRACT SEGMENT MODULE
================================================================================

This module provides functionality to extract segments from video files using
FFmpeg. It preserves the original video quality by using stream copying (no
re-encoding), making the extraction process fast and lossless.

Key Features:
    - Lossless extraction using FFmpeg's copy codec
    - Support for time-based segment selection (start/end or start/duration)
    - Flexible time format support (HH:MM:SS or seconds)
    - Automatic timestamp correction for clean cuts
    - Detailed progress and status reporting
    - Output folder cleanup to prevent mixing old and new outputs (IMPORTANT!)
    - Smart fallback: uses existing segment if original input is missing

Dependencies:
    - imageio-ffmpeg package (pip install imageio-ffmpeg)
    - Python 3.6+ (for f-strings and type hints)

Usage:
    1. IMPORTANT: Call delete_output_folder() first to clear old outputs!
       This prevents mixing old results with new ones.
    2. Create an ExtractSegmentConfig instance with your parameters
    3. Call extract_segment() with the config
    
    Or run directly from command line after configuring the defaults.

Example:
    >>> # Clean up old outputs
    >>> delete_output_folder("outputs")
    
    >>> # Extract a segment
    >>> config = ExtractSegmentConfig(
    ...     input_video="path/to/input.mp4",
    ...     output_video="path/to/output.mp4",
    ...     start_time="00:01:30",
    ...     end_time="00:02:00"
    ... )
    >>> success = extract_segment(config)

Author: LoopingView Project
================================================================================
"""

import subprocess
import os
import shutil
from dataclasses import dataclass
from typing import Optional
import imageio_ffmpeg


# ============================================================================
# CLEANUP FUNCTION
# ============================================================================

def delete_output_folder(folder_path: str = "outputs") -> bool:
    """
    Delete the specified output folder and all its contents.
    
    IMPORTANT: Always call this function before running the pipeline!
    This prevents mixing old outputs with new ones, which can cause
    confusion and incorrect results in subsequent processing steps.
    
    Warns the user to save old outputs elsewhere before proceeding.
    Press ENTER to continue or Ctrl+C to abort.
    
    Args:
        folder_path (str): Path to the folder to delete. Default: "outputs"
            
    Returns:
        bool: True if folder was deleted successfully or didn't exist,
              False if deletion failed.
    """
    
    # Check if folder exists
    if not os.path.exists(folder_path):
        print(f"ℹ Folder does not exist: {folder_path}")
        return True
    
    print("\n" + "=" * 60)
    print("⚠ WARNING: Output folder will be deleted!")
    print("=" * 60)
    print(f"Folder: {folder_path}")
    print("\nSave old outputs somewhere else if needed.")
    print("Press ENTER to continue or Ctrl+C to abort...")
    print("=" * 60)
    
    input()
    
    # Delete the folder
    try:
        shutil.rmtree(folder_path)
        print(f"✓ Folder deleted: {folder_path}\n")
        return True
    except Exception as e:
        print(f"✗ Error deleting folder: {e}")
        return False


# ============================================================================
# CONFIGURATION CLASS
# ============================================================================

@dataclass
class ExtractSegmentConfig:
    """
    Configuration class for video segment extraction.
    
    This dataclass holds all parameters required for extracting a segment
    from a video file. It provides a clean, type-safe way to configure
    the extraction process.
    
    Attributes:
        input_video (str): 
            Path to the source video file. Can be absolute or relative path.
            Supports any video format that FFmpeg can read (MP4, AVI, MKV, etc.).
            Default: "" (empty - must be set before extraction)
            
        output_video (str): 
            Path where the extracted segment will be saved. The output format
            is determined by the file extension. Should match input format
            for best compatibility when using copy codec.
            Default: "" (empty - must be set before extraction)
            
        start_time (str): 
            The timestamp where extraction should begin. 
            Supported formats:
                - "HH:MM:SS" (e.g., "00:05:30" for 5 minutes 30 seconds)
                - "HH:MM:SS.mmm" (e.g., "00:05:30.500" for millisecond precision)
                - "SS" or "SS.mmm" (e.g., "330" or "330.5" for seconds)
            Default: "" (empty - must be set before extraction)
            
        end_time (Optional[str]): 
            The timestamp where extraction should end. Uses same format as
            start_time. Either end_time OR duration should be specified,
            not both. If both are empty, extraction continues to end of file.
            Default: None
            
        duration (Optional[str]): 
            Duration of the segment to extract, in seconds. Alternative to
            specifying end_time. Can include decimals for sub-second precision.
            Examples: "10", "30.5", "120"
            Default: None
    
    Example:
        >>> # Extract from 1:30 to 2:00
        >>> config = ExtractSegmentConfig(
        ...     input_video="movie.mp4",
        ...     output_video="clip.mp4", 
        ...     start_time="00:01:30",
        ...     end_time="00:02:00"
        ... )
        
        >>> # Extract 30 seconds starting at 1:30
        >>> config = ExtractSegmentConfig(
        ...     input_video="movie.mp4",
        ...     output_video="clip.mp4",
        ...     start_time="00:01:30",
        ...     duration="30"
        ... )
    
    Notes:
        - When using copy codec, cuts may not be frame-accurate due to keyframe
          positioning. For precise cuts, re-encoding would be required.
        - The output container format should ideally match the input for
          seamless stream copying.
    """
    
    # --------------------------------------------------------------------------
    # Input/Output Paths
    # --------------------------------------------------------------------------
    input_video: str = ""       # Source video file path (required)
    output_video: str = ""      # Destination video file path (required)
    
    # --------------------------------------------------------------------------
    # Time Selection Parameters
    # --------------------------------------------------------------------------
    start_time: str = ""        # Segment start timestamp (required)
    end_time: Optional[str] = None      # Segment end timestamp (optional)
    duration: Optional[str] = None      # Segment duration in seconds (optional)
    
    def validate(self) -> bool:
        """
        Validate the configuration parameters.
        
        Checks that all required parameters are set and that the configuration
        is logically consistent (e.g., not both end_time and duration).
        
        Returns:
            bool: True if configuration is valid
            
        Raises:
            ValueError: If required parameters are missing or invalid
        """
        # Check required parameters are not empty
        if not self.input_video:
            raise ValueError("input_video is required but was empty")
        if not self.output_video:
            raise ValueError("output_video is required but was empty")
        if not self.start_time:
            raise ValueError("start_time is required but was empty")
            
        # Warn if both end_time and duration are specified
        if self.end_time and self.duration:
            print("⚠ Warning: Both end_time and duration specified. "
                  "end_time will be used, duration will be ignored.")
        
        return True


# ============================================================================
# DEFAULT CONFIGURATION INSTANCE
# ============================================================================

# Create a default configuration instance with empty/zero values.
# Modify these values before running, or create a new config instance.
CONFIG = ExtractSegmentConfig(
    input_video="",         # Set your input video path here
    output_video="",        # Set your output video path here
    start_time="",          # Set start time (e.g., "00:01:30")
    end_time=None,          # Set end time (e.g., "00:02:00") OR use duration
    duration=None,          # Set duration in seconds (e.g., "30")
)


# ============================================================================
# MAIN EXTRACTION FUNCTION
# ============================================================================

def extract_segment(config: ExtractSegmentConfig) -> bool:
    """
    Extract a video segment using FFmpeg with lossless quality (copy codec).
    
    This function extracts a portion of a video file without re-encoding,
    preserving the original quality while being extremely fast. It uses
    FFmpeg's stream copy feature to directly copy the video and audio
    streams without any transcoding.
    
    Args:
        config (ExtractSegmentConfig): 
            Configuration object containing all extraction parameters.
            Must have at minimum: input_video, output_video, and start_time.
            
    Returns:
        bool: True if extraction was successful (or existing segment is used),
              False if neither input video nor output segment exists.
        
    Raises:
        ValueError: If the configuration is invalid (via config.validate()).
    
    Fallback Behavior:
        - If input video exists: Normal extraction proceeds
        - If input video is missing BUT output segment exists: 
          Returns True and uses existing segment (no extraction needed)
        - If input video is missing AND output segment is missing:
          Returns False with error message (cannot proceed)
        
    Technical Details:
        FFmpeg Command Structure:
            ffmpeg -i <input> -ss <start> [-to <end>|-t <duration>] 
                   -c copy -avoid_negative_ts make_zero -y <output>
        
        Flags Explained:
            -i <input>          : Input file path
            -ss <start>         : Seek to start position
            -to <end>           : End at specific timestamp
            -t <duration>       : Alternative: extract for duration
            -c copy             : Copy all streams without re-encoding
            -avoid_negative_ts  : Fix timestamp issues at segment start
            -y                  : Overwrite output file if exists
    
    Performance Notes:
        - Stream copying is extremely fast (limited by disk I/O, not CPU)
        - No quality loss since streams are not re-encoded
        - Cut points may not be frame-accurate (depends on keyframes)
        - For frame-accurate cuts, remove "-c copy" to enable re-encoding
    
    Example:
        >>> config = ExtractSegmentConfig(
        ...     input_video="source.mp4",
        ...     output_video="clip.mp4",
        ...     start_time="00:05:00",
        ...     end_time="00:05:30"
        ... )
        >>> success = extract_segment(config)
        >>> if success:
        ...     print("Extraction complete!")
    """
    
    # --------------------------------------------------------------------------
    # Step 1: Validate Configuration
    # --------------------------------------------------------------------------
    # Ensure all required parameters are set and configuration is consistent
    config.validate()
    
    # --------------------------------------------------------------------------
    # Step 2: Verify Input File Exists (or use existing segment)
    # --------------------------------------------------------------------------
    # Check that the source video file exists before attempting extraction
    # If input doesn't exist but output segment already exists, use existing
    if not os.path.exists(config.input_video):
        if os.path.exists(config.output_video):
            # Output segment already exists, skip extraction
            print("=" * 60)
            print("EXTRACT VIDEO SEGMENT")
            print("=" * 60)
            print(f"ℹ Original input video not found: {config.input_video}")
            print(f"✓ Using existing segment video: {config.output_video}")
            print("=" * 60)
            return True
        else:
            # Neither input nor output exists - cannot proceed
            print("=" * 60)
            print("✗ ERROR: Cannot extract segment")
            print("=" * 60)
            print(f"  Original input video not found: {config.input_video}")
            print(f"  Segment video also not found: {config.output_video}")
            print("  Please provide a valid input video or existing segment.")
            print("=" * 60)
            return False
    
    # --------------------------------------------------------------------------
    # Step 3: Build FFmpeg Command
    # --------------------------------------------------------------------------
    # Construct the FFmpeg command with all necessary parameters
    
    # Get FFmpeg executable from imageio_ffmpeg
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    
    # Base command: ffmpeg with input file and start position
    cmd = [
        ffmpeg_exe,                 # FFmpeg executable from imageio_ffmpeg
        "-i", config.input_video,   # Input file specification
        "-ss", config.start_time,   # Seek to start time position
    ]
    
    # Add end time OR duration (end_time takes precedence if both specified)
    if config.end_time:
        # Use -to flag to specify absolute end timestamp
        cmd.extend(["-to", config.end_time])
    elif config.duration:
        # Use -t flag to specify relative duration from start
        cmd.extend(["-t", config.duration])
    # Note: If neither is specified, extraction continues to end of file
    
    # Add output options for lossless copying
    cmd.extend([
        "-c", "copy",               # Copy codec: no re-encoding (preserves quality)
        "-avoid_negative_ts", "make_zero",  # Fix potential timestamp issues
        "-y",                       # Overwrite output file without asking
        config.output_video         # Output file path
    ])
    
    # --------------------------------------------------------------------------
    # Step 4: Display Extraction Information
    # --------------------------------------------------------------------------
    # Print detailed information about the extraction operation
    
    print("=" * 60)
    print("EXTRACT VIDEO SEGMENT")
    print("=" * 60)
    print(f"Input:  {config.input_video}")
    print(f"Output: {config.output_video}")
    print(f"Start:  {config.start_time}")
    
    # Display end point (either end_time or duration)
    if config.end_time:
        print(f"End:    {config.end_time}")
    elif config.duration:
        print(f"Duration: {config.duration}s")
    else:
        print("End:    (end of file)")
    
    print("-" * 60)
    print(f"Command: {' '.join(cmd)}")
    print("-" * 60)
    
    # --------------------------------------------------------------------------
    # Step 5: Execute FFmpeg Command
    # --------------------------------------------------------------------------
    # Run FFmpeg as a subprocess and capture output
    
    result = subprocess.run(
        cmd,
        capture_output=True,    # Capture stdout and stderr
        text=True               # Return output as string (not bytes)
    )
    
    # --------------------------------------------------------------------------
    # Step 6: Process Results and Report Status
    # --------------------------------------------------------------------------
    
    if result.returncode == 0:
        # Extraction successful
        print("✓ Segment extracted successfully!")
        print(f"  Saved to: {config.output_video}")
        
        # Calculate and display file sizes for comparison
        input_size_mb = os.path.getsize(config.input_video) / (1024 * 1024)
        output_size_mb = os.path.getsize(config.output_video) / (1024 * 1024)
        
        print(f"  Input size:  {input_size_mb:.2f} MB")
        print(f"  Output size: {output_size_mb:.2f} MB")
        
        # Calculate and display size ratio
        if input_size_mb > 0:
            ratio = (output_size_mb / input_size_mb) * 100
            print(f"  Size ratio:  {ratio:.1f}% of original")
    else:
        # Extraction failed - display error information
        print("✗ Error extracting segment:")
        print(result.stderr)
    
    print("=" * 60)
    
    # Return success status
    return result.returncode == 0


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    """
    Main entry point when running script directly.
    
    This block executes when the script is run from command line:
        python extract_segment.py
    
    Before running, ensure the CONFIG object at the top of this file
    has been configured with valid paths and times, or modify the
    example configuration below.
    """
    
    # -------------------------------------------------------------------------
    # Option 1: Use the global CONFIG object (modify CONFIG above)
    # -------------------------------------------------------------------------
    # extract_segment(CONFIG)
    
    # -------------------------------------------------------------------------
    # Option 2: Create a custom configuration inline
    # -------------------------------------------------------------------------
    # Example configuration - modify these values for your use case
    custom_config = ExtractSegmentConfig(
        input_video="inputs/original_gopro.mp4",    # Source video
        output_video="inputs/seg_gopro_video.mp4",  # Output segment
        # start_time="00:06:05",                      # Start at 6:05
        start_time="00:06:09",                      # Start at 6:09
        end_time="00:06:23",                        # End at 6:23
        # duration="18",                            # Alternative: 18 seconds
    )
    
    # Delete outputs folder before running
    delete_output_folder("outputs")
    
    # Run the extraction with our configuration
    extract_segment(custom_config)
