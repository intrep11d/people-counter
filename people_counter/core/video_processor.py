"""Main video processing pipeline for people counting."""

import cv2
import time
import numpy as np
from pathlib import Path
from typing import Optional, Callable
from people_counter.core.detector import PersonDetector
from people_counter.tracking.sort import SORTTracker
from people_counter.core.counter import PeopleCounter
from people_counter.utils.visualization import Visualizer
from people_counter.utils.logger import DataLogger


class VideoProcessor:
    """Main video processing pipeline."""

    def __init__(self, config):
        """
        Initialize video processor.

        Args:
            config: Configuration object
        """
        self.config = config

        # Initialize components
        self.detector = PersonDetector(config)
        self.tracker = SORTTracker(config)
        self.counter = PeopleCounter(config)
        self.visualizer = Visualizer(config)
        self.logger = None  # Created when processing starts

        # Video settings
        self.resize_width = config.get('video.resize_width', None)
        self.frame_skip = config.get('video.frame_skip', 1)
        self.output_codec = config.get('video.output_codec', 'mp4v')

        # Performance tracking
        self.fps_history = []
        self.processing_start_time = None

        print("[VideoProcessor] Initialized successfully")

    def process_video(self, input_path: str, output_path: Optional[str] = None,
                     progress_callback: Optional[Callable] = None):
        """
        Process video file and count people crossing line.

        Args:
            input_path: Path to input video file
            output_path: Path to output video file (None = use config)
            progress_callback: Optional callback function(frame_num, total_frames, stats)
        """
        input_path = Path(input_path)

        if not input_path.exists():
            raise FileNotFoundError(f"Input video not found: {input_path}")

        # Set output path
        if output_path is None:
            output_path = self.config.get('video.output_path', 'data/output/processed.mp4')

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\n[VideoProcessor] Processing video: {input_path}")
        print(f"[VideoProcessor] Output will be saved to: {output_path}")

        # Initialize logger
        session_name = input_path.stem + "_" + time.strftime('%Y%m%d_%H%M%S')
        self.logger = DataLogger(self.config, session_name)

        # Open video
        cap = cv2.VideoCapture(str(input_path))

        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {input_path}")

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"[VideoProcessor] Video properties: {frame_width}x{frame_height} @ {fps} FPS")
        print(f"[VideoProcessor] Total frames: {total_frames}")

        # Calculate output dimensions
        if self.resize_width is not None:
            scale_factor = self.resize_width / frame_width
            out_width = self.resize_width
            out_height = int(frame_height * scale_factor)
            print(f"[VideoProcessor] Resizing to: {out_width}x{out_height}")
        else:
            out_width = frame_width
            out_height = frame_height
            scale_factor = 1.0

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*self.output_codec)
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (out_width, out_height))

        if not out.isOpened():
            print(f"[VideoProcessor] Warning: Could not open video writer with {self.output_codec}")
            print("[VideoProcessor] Trying alternative codec (MJPG)")
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (out_width, out_height))

        # Warm up detector
        self.detector.warmup((out_height, out_width, 3))

        # Processing loop
        frame_number = 0
        processed_frames = 0
        self.processing_start_time = time.time()

        print("\n[VideoProcessor] Starting processing...")
        print("-" * 60)

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                frame_number += 1

                # Skip frames if configured
                if frame_number % self.frame_skip != 0:
                    continue

                # Resize frame if needed
                if self.resize_width is not None:
                    frame = cv2.resize(frame, (out_width, out_height))

                # Process frame
                frame_start_time = time.time()

                # Detect people
                detections = self.detector.detect(frame)

                # Update tracker
                tracks = self.tracker.update(detections)

                # Update counter
                self.counter.update(tracks, frame_number)

                # Get counts
                count_in, count_out, net_count = self.counter.get_counts()

                # Calculate FPS
                frame_time = time.time() - frame_start_time
                current_fps = 1.0 / frame_time if frame_time > 0 else 0
                self.fps_history.append(current_fps)

                # Keep only last 30 FPS measurements
                if len(self.fps_history) > 30:
                    self.fps_history.pop(0)

                avg_fps = sum(self.fps_history) / len(self.fps_history)

                # Visualize
                output_frame = self.visualizer.draw_all(
                    frame=frame,
                    tracks=tracks,
                    line_start=self.counter.line_start,
                    line_end=self.counter.line_end,
                    count_in=count_in,
                    count_out=count_out,
                    fps=avg_fps,
                    frame_number=frame_number
                )

                # Write frame
                out.write(output_frame)

                # Log frame statistics
                self.logger.log_frame_statistics(frame_number, {
                    'detections': len(detections),
                    'active_tracks': len(tracks),
                    'cumulative_in': count_in,
                    'cumulative_out': count_out,
                    'fps': avg_fps
                })

                # Log crossing events
                for event in self.counter.get_recent_crossings(1):
                    if event.frame_number == frame_number:
                        self.logger.log_crossing_event(event)

                processed_frames += 1

                # Progress callback
                if progress_callback is not None:
                    stats = {
                        'in': count_in,
                        'out': count_out,
                        'net': net_count,
                        'fps': avg_fps,
                        'tracks': len(tracks)
                    }
                    progress_callback(frame_number, total_frames, stats)

                # Print progress
                if frame_number % 100 == 0:
                    progress = (frame_number / total_frames) * 100
                    print(f"[VideoProcessor] Frame {frame_number}/{total_frames} "
                          f"({progress:.1f}%) | FPS: {avg_fps:.1f} | "
                          f"IN:{count_in} OUT:{count_out} NET:{net_count}")

        except KeyboardInterrupt:
            print("\n[VideoProcessor] Processing interrupted by user")

        except Exception as e:
            print(f"\n[VideoProcessor] Error during processing: {e}")
            raise

        finally:
            # Cleanup
            cap.release()
            out.release()

            # Calculate and log summary
            total_time = time.time() - self.processing_start_time
            avg_fps = processed_frames / total_time if total_time > 0 else 0

            summary = {
                'input_video': str(input_path),
                'output_video': str(output_path),
                'total_frames': total_frames,
                'processed_frames': processed_frames,
                'processing_time_seconds': total_time,
                'average_fps': avg_fps,
                **self.counter.get_statistics()
            }

            self.logger.write_summary(summary)
            self.logger.finalize()

            print("\n" + "-" * 60)
            print("[VideoProcessor] Processing complete!")
            print(f"  Total frames: {processed_frames}")
            print(f"  Processing time: {total_time:.1f}s")
            print(f"  Average FPS: {avg_fps:.1f}")
            print(f"  People IN: {summary['total_in']}")
            print(f"  People OUT: {summary['total_out']}")
            print(f"  Net count: {summary['net_count']}")
            print(f"\n  Output video: {output_path}")
            print(f"  Log files: {self.logger.output_dir}")
            print("-" * 60 + "\n")

        return summary

    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Process a single frame (useful for real-time/GUI applications).

        Args:
            frame: Input frame as numpy array

        Returns:
            Tuple of (output_frame, tracks, counts)
        """
        # Detect people
        detections = self.detector.detect(frame)

        # Update tracker
        tracks = self.tracker.update(detections)

        # Update counter (use dummy frame number)
        self.counter.update(tracks, 0)

        # Get counts
        count_in, count_out, net_count = self.counter.get_counts()

        # Visualize
        output_frame = self.visualizer.draw_all(
            frame=frame,
            tracks=tracks,
            line_start=self.counter.line_start,
            line_end=self.counter.line_end,
            count_in=count_in,
            count_out=count_out
        )

        return output_frame, tracks, (count_in, count_out, net_count)

    def reset(self):
        """Reset processor to initial state."""
        self.tracker.reset()
        self.counter.reset()
        self.fps_history = []
        print("[VideoProcessor] Processor reset")

    def get_detector_info(self) -> dict:
        """Get detector information."""
        return self.detector.get_model_info()

    def __repr__(self) -> str:
        """String representation."""
        return f"VideoProcessor(detector={self.detector}, tracker={self.tracker})"
