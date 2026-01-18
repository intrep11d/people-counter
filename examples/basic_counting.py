#!/usr/bin/env python3
"""
Basic People Counting Example

This script demonstrates the basic usage of the people counter library.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from people_counter.utils.config_manager import ConfigManager
from people_counter.core.video_processor import VideoProcessor


def main():
    """Basic counting example."""

    # Load default configuration
    config = ConfigManager()

    # Optionally modify configuration
    config.set('detection.model', 'yolov8s')
    config.set('detection.confidence_threshold', 0.5)
    config.set('counting_line.start_point', [100, 300])
    config.set('counting_line.end_point', [700, 300])

    # Create video processor
    processor = VideoProcessor(config)

    # Define input and output paths
    input_video = "data/input/sample.mp4"
    output_video = "data/output/result.mp4"

    print(f"Processing video: {input_video}")

    # Process video with progress callback
    def progress_callback(frame_num, total_frames, stats):
        """Print progress every 50 frames."""
        if frame_num % 50 == 0:
            progress = (frame_num / total_frames) * 100
            print(f"Progress: {progress:.1f}% - IN:{stats['in']} OUT:{stats['out']} FPS:{stats['fps']:.1f}")

    # Process the video
    summary = processor.process_video(
        input_path=input_video,
        output_path=output_video,
        progress_callback=progress_callback
    )

    # Print results
    print("\n" + "="*50)
    print("Results:")
    print("="*50)
    print(f"People IN:  {summary['total_in']}")
    print(f"People OUT: {summary['total_out']}")
    print(f"Net Count:  {summary['net_count']}")
    print(f"Total Crossings: {summary['total_crossings']}")
    print(f"Unique Tracks: {summary['unique_tracks']}")
    print(f"Processing Time: {summary['processing_time_seconds']:.1f}s")
    print(f"Average FPS: {summary['average_fps']:.1f}")
    print("="*50)


if __name__ == '__main__':
    main()
