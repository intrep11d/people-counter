#!/usr/bin/env python3
"""
People Counter - CLI Entry Point

Command-line interface for the people counting application.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from people_counter.utils.config_manager import ConfigManager
from people_counter.core.video_processor import VideoProcessor


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description='People Counter - Count people crossing a line in video',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process video with default settings
  python main.py input.mp4

  # Process with custom output path
  python main.py input.mp4 -o output.mp4

  # Use custom configuration file
  python main.py input.mp4 -c my_config.yaml

  # Specify counting line coordinates
  python main.py input.mp4 --line-start 100 300 --line-end 700 300

  # Use specific YOLOv8 model variant
  python main.py input.mp4 --model yolov8m
        """
    )

    # Required arguments
    parser.add_argument('input', type=str,
                       help='Path to input video file')

    # Optional arguments
    parser.add_argument('-o', '--output', type=str,
                       help='Path to output video file (default: from config)')

    parser.add_argument('-c', '--config', type=str,
                       help='Path to configuration file (default: configs/default_config.yaml)')

    parser.add_argument('--line-start', type=int, nargs=2, metavar=('X', 'Y'),
                       help='Counting line start point (x y coordinates)')

    parser.add_argument('--line-end', type=int, nargs=2, metavar=('X', 'Y'),
                       help='Counting line end point (x y coordinates)')

    parser.add_argument('--model', type=str,
                       choices=['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x'],
                       help='YOLOv8 model variant to use')

    parser.add_argument('--confidence', type=float,
                       help='Detection confidence threshold (0.0-1.0)')

    parser.add_argument('--no-save', action='store_true',
                       help='Do not save output video (useful for testing)')

    parser.add_argument('--no-logs', action='store_true',
                       help='Disable data logging')

    args = parser.parse_args()

    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input video not found: {input_path}")
        sys.exit(1)

    print("=" * 70)
    print("People Counter - YOLOv8 Person Tracking")
    print("=" * 70)
    print()

    try:
        # Load configuration
        config = ConfigManager(args.config)
        print(f"[Main] Configuration loaded from: {config.config_path}")

        # Override config with command-line arguments
        if args.line_start:
            config.set('counting_line.start_point', args.line_start)
            print(f"[Main] Counting line start set to: {args.line_start}")

        if args.line_end:
            config.set('counting_line.end_point', args.line_end)
            print(f"[Main] Counting line end set to: {args.line_end}")

        if args.model:
            config.set('detection.model', args.model)
            print(f"[Main] Model set to: {args.model}")

        if args.confidence:
            config.set('detection.confidence_threshold', args.confidence)
            print(f"[Main] Confidence threshold set to: {args.confidence}")

        if args.no_logs:
            config.set('logging.enabled', False)
            print("[Main] Logging disabled")

        # Create video processor
        processor = VideoProcessor(config)

        # Determine output path
        if args.no_save:
            output_path = None
            print("[Main] Output video will not be saved")
        else:
            output_path = args.output if args.output else config.get('video.output_path')

        print()

        # Process video
        summary = processor.process_video(
            input_path=str(input_path),
            output_path=output_path
        )

        # Print final summary
        print("\n" + "=" * 70)
        print("Processing Summary")
        print("=" * 70)
        print(f"Input video:      {input_path}")
        if output_path:
            print(f"Output video:     {output_path}")
        print(f"Total frames:     {summary['processed_frames']}")
        print(f"Processing time:  {summary['processing_time_seconds']:.1f}s")
        print(f"Average FPS:      {summary['average_fps']:.1f}")
        print(f"")
        print(f"People IN:        {summary['total_in']}")
        print(f"People OUT:       {summary['total_out']}")
        print(f"Net count:        {summary['net_count']}")
        print(f"Total crossings:  {summary['total_crossings']}")
        print(f"Unique tracks:    {summary['unique_tracks']}")
        print("=" * 70)
        print()

        return 0

    except KeyboardInterrupt:
        print("\n\n[Main] Interrupted by user")
        return 1

    except Exception as e:
        print(f"\n[Main] Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
