"""Data logging utilities for CSV and JSON export."""

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from people_counter.core.counter import CrossingEvent


class DataLogger:
    """Handles logging of crossing events and statistics to CSV and JSON formats."""

    def __init__(self, config, session_name: Optional[str] = None):
        """
        Initialize data logger.

        Args:
            config: Configuration object
            session_name: Optional session name for log files
        """
        self.config = config
        self.enabled = config.get('logging.enabled', True)
        self.output_dir = Path(config.get('logging.output_dir', 'data/logs'))
        self.formats = config.get('logging.formats', ['csv', 'json'])
        self.log_detections = config.get('logging.log_detections', False)
        self.log_frame_stats = config.get('logging.log_frame_stats', True)
        self.log_crossings = config.get('logging.log_crossings', True)
        self.buffer_size = config.get('logging.buffer_size', 100)

        # Create output directory if it doesn't exist
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Generate session name if not provided
        if session_name is None:
            session_name = datetime.now().strftime('%Y%m%d_%H%M%S')

        self.session_name = session_name
        self.session_start_time = datetime.now()

        # Data buffers
        self.crossing_events_buffer = []
        self.frame_stats_buffer = []
        self.detection_buffer = []

        # Session data
        self.session_data = {
            'session_info': {
                'session_name': session_name,
                'start_time': self.session_start_time.isoformat(),
                'configuration': config.to_dict() if hasattr(config, 'to_dict') else {}
            },
            'crossing_events': [],
            'frame_statistics': [],
            'detections': []
        }

        print(f"[Logger] Initialized with output directory: {self.output_dir}")
        print(f"[Logger] Session name: {session_name}")
        print(f"[Logger] Formats: {', '.join(self.formats)}")

    def log_crossing_event(self, event: CrossingEvent):
        """
        Log a crossing event.

        Args:
            event: CrossingEvent object
        """
        if not self.enabled or not self.log_crossings:
            return

        event_dict = event.to_dict()
        self.crossing_events_buffer.append(event_dict)
        self.session_data['crossing_events'].append(event_dict)

        # Flush buffer if full
        if len(self.crossing_events_buffer) >= self.buffer_size:
            self._flush_crossing_events()

    def log_frame_statistics(self, frame_num: int, stats: Dict[str, Any]):
        """
        Log frame-level statistics.

        Args:
            frame_num: Frame number
            stats: Dictionary with statistics
        """
        if not self.enabled or not self.log_frame_stats:
            return

        frame_stat = {
            'frame': frame_num,
            'timestamp': datetime.now().isoformat(),
            **stats
        }

        self.frame_stats_buffer.append(frame_stat)
        self.session_data['frame_statistics'].append(frame_stat)

        # Flush buffer if full
        if len(self.frame_stats_buffer) >= self.buffer_size:
            self._flush_frame_stats()

    def log_detection(self, frame_num: int, track_id: int, bbox: tuple, confidence: float):
        """
        Log a detection.

        Args:
            frame_num: Frame number
            track_id: Track ID
            bbox: Bounding box as (x1, y1, x2, y2)
            confidence: Detection confidence
        """
        if not self.enabled or not self.log_detections:
            return

        detection = {
            'frame': frame_num,
            'track_id': track_id,
            'bbox': list(bbox),
            'confidence': confidence,
            'timestamp': datetime.now().isoformat()
        }

        self.detection_buffer.append(detection)
        self.session_data['detections'].append(detection)

        # Flush buffer if full
        if len(self.detection_buffer) >= self.buffer_size:
            self._flush_detections()

    def _flush_crossing_events(self):
        """Flush crossing events buffer to disk."""
        if not self.crossing_events_buffer:
            return

        if 'csv' in self.formats:
            self._append_to_csv('crossing_events.csv', self.crossing_events_buffer,
                               ['timestamp', 'frame_number', 'track_id', 'direction',
                                'position'])

        self.crossing_events_buffer = []

    def _flush_frame_stats(self):
        """Flush frame statistics buffer to disk."""
        if not self.frame_stats_buffer:
            return

        if 'csv' in self.formats:
            if self.frame_stats_buffer:
                keys = list(self.frame_stats_buffer[0].keys())
                self._append_to_csv('frame_statistics.csv', self.frame_stats_buffer, keys)

        self.frame_stats_buffer = []

    def _flush_detections(self):
        """Flush detections buffer to disk."""
        if not self.detection_buffer:
            return

        if 'csv' in self.formats:
            self._append_to_csv('detections.csv', self.detection_buffer,
                               ['frame', 'track_id', 'bbox', 'confidence', 'timestamp'])

        self.detection_buffer = []

    def _append_to_csv(self, filename: str, data: List[Dict], fieldnames: List[str]):
        """
        Append data to CSV file.

        Args:
            filename: CSV filename
            data: List of dictionaries to write
            fieldnames: CSV column names
        """
        filepath = self.output_dir / f"{self.session_name}_{filename}"
        file_exists = filepath.exists()

        with open(filepath, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')

            if not file_exists:
                writer.writeheader()

            for row in data:
                # Convert position tuple to string if present
                if 'position' in row and isinstance(row['position'], tuple):
                    row = row.copy()
                    row['position'] = f"{row['position'][0]:.1f},{row['position'][1]:.1f}"
                writer.writerow(row)

    def write_summary(self, summary: Dict[str, Any]):
        """
        Write summary statistics to file.

        Args:
            summary: Dictionary with summary statistics
        """
        if not self.enabled:
            return

        # Add session info to summary
        summary['session_name'] = self.session_name
        summary['session_start'] = self.session_start_time.isoformat()
        summary['session_end'] = datetime.now().isoformat()

        # Add to session data
        self.session_data['summary'] = summary

        # Write to CSV
        if 'csv' in self.formats:
            filepath = self.output_dir / f"{self.session_name}_summary.csv"
            with open(filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['metric', 'value'])
                for key, value in summary.items():
                    writer.writerow([key, value])

        print(f"[Logger] Summary written to {self.output_dir}")

    def finalize(self):
        """
        Finalize logging and write all remaining data.
        """
        if not self.enabled:
            return

        # Flush all buffers
        self._flush_crossing_events()
        self._flush_frame_stats()
        self._flush_detections()

        # Write JSON file with complete session data
        if 'json' in self.formats:
            json_path = self.output_dir / f"{self.session_name}_session.json"
            with open(json_path, 'w') as f:
                json.dump(self.session_data, f, indent=2)
            print(f"[Logger] JSON session data written to {json_path}")

        print(f"[Logger] Logging finalized for session: {self.session_name}")

    def get_output_paths(self) -> Dict[str, Path]:
        """
        Get paths to all output files.

        Returns:
            Dictionary mapping file types to paths
        """
        paths = {}

        if 'csv' in self.formats:
            if self.log_crossings:
                paths['crossing_events_csv'] = self.output_dir / f"{self.session_name}_crossing_events.csv"
            if self.log_frame_stats:
                paths['frame_stats_csv'] = self.output_dir / f"{self.session_name}_frame_statistics.csv"
            if self.log_detections:
                paths['detections_csv'] = self.output_dir / f"{self.session_name}_detections.csv"
            paths['summary_csv'] = self.output_dir / f"{self.session_name}_summary.csv"

        if 'json' in self.formats:
            paths['session_json'] = self.output_dir / f"{self.session_name}_session.json"

        return paths

    def __repr__(self) -> str:
        """String representation of logger."""
        return (f"DataLogger(session='{self.session_name}', "
                f"formats={self.formats}, enabled={self.enabled})")
