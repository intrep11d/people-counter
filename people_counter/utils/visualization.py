"""Visualization utilities for drawing bounding boxes, tracks, and counting information."""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict


class Visualizer:
    """Handles all visualization for the people counter."""

    def __init__(self, config):
        """
        Initialize visualizer.

        Args:
            config: Configuration object with visualization settings
        """
        self.config = config
        self.show_bboxes = config.get('visualization.show_bounding_boxes', True)
        self.show_track_ids = config.get('visualization.show_track_ids', True)
        self.show_line = config.get('visualization.show_counting_line', True)
        self.show_trajectory = config.get('visualization.show_trajectory', True)
        self.trajectory_length = config.get('visualization.trajectory_length', 10)
        self.font_scale = config.get('visualization.font_scale', 0.6)
        self.line_thickness = config.get('visualization.line_thickness', 2)

        # Colors (BGR format)
        colors = config.get('visualization.colors', {})
        self.bbox_color = tuple(colors.get('bbox', [0, 255, 0]))
        self.line_color = tuple(colors.get('counting_line', [255, 0, 0]))
        self.trajectory_color = tuple(colors.get('trajectory', [255, 255, 0]))
        self.text_color = tuple(colors.get('text', [255, 255, 255]))
        self.in_count_color = tuple(colors.get('in_count', [0, 255, 0]))
        self.out_count_color = tuple(colors.get('out_count', [0, 0, 255]))

        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def draw_detections(self, frame: np.ndarray,
                       detections: List[Tuple[int, int, int, int, float]]) -> np.ndarray:
        """
        Draw detection bounding boxes on frame.

        Args:
            frame: Input frame
            detections: List of detections as (x1, y1, x2, y2, confidence)

        Returns:
            Frame with detections drawn
        """
        if not self.show_bboxes:
            return frame

        for detection in detections:
            x1, y1, x2, y2, conf = detection

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.bbox_color, self.line_thickness)

            # Draw confidence
            label = f"{conf:.2f}"
            label_size, _ = cv2.getTextSize(label, self.font, self.font_scale, 1)
            y_label = max(y1 - 10, label_size[1])

            cv2.putText(frame, label, (x1, y_label),
                       self.font, self.font_scale, self.text_color, 1)

        return frame

    def draw_tracks(self, frame: np.ndarray, tracks: List) -> np.ndarray:
        """
        Draw tracked objects with IDs and trajectories.

        Args:
            frame: Input frame
            tracks: List of track objects

        Returns:
            Frame with tracks drawn
        """
        for track in tracks:
            if not track.is_confirmed():
                continue

            bbox = track.get_bbox()
            track_id = track.track_id

            if bbox is None:
                continue

            x1, y1, x2, y2 = [int(v) for v in bbox]

            # Draw bounding box
            if self.show_bboxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), self.bbox_color, self.line_thickness)

            # Draw track ID
            if self.show_track_ids:
                label = f"ID:{track_id}"
                label_size, _ = cv2.getTextSize(label, self.font, self.font_scale, 2)
                y_label = max(y1 - 10, label_size[1])

                # Draw background for text
                cv2.rectangle(frame,
                            (x1, y_label - label_size[1] - 5),
                            (x1 + label_size[0], y_label + 5),
                            self.bbox_color, -1)

                cv2.putText(frame, label, (x1, y_label),
                           self.font, self.font_scale, self.text_color, 2)

            # Draw trajectory
            if self.show_trajectory and len(track.trajectory) > 1:
                points = track.get_trajectory_list(self.trajectory_length)
                for i in range(len(points) - 1):
                    if points[i] is None or points[i+1] is None:
                        continue

                    pt1 = (int(points[i][0]), int(points[i][1]))
                    pt2 = (int(points[i+1][0]), int(points[i+1][1]))

                    # Fade effect: older points are more transparent
                    alpha = (i + 1) / len(points)
                    thickness = max(1, int(self.line_thickness * alpha))

                    cv2.line(frame, pt1, pt2, self.trajectory_color, thickness)

        return frame

    def draw_counting_line(self, frame: np.ndarray,
                          line_start: Tuple[int, int],
                          line_end: Tuple[int, int]) -> np.ndarray:
        """
        Draw counting line with directional arrow.

        Args:
            frame: Input frame
            line_start: Start point of counting line (x, y)
            line_end: End point of counting line (x, y)

        Returns:
            Frame with counting line drawn
        """
        if not self.show_line:
            return frame

        # Draw main counting line
        cv2.line(frame, line_start, line_end, self.line_color, self.line_thickness + 1)

        # Draw circles at endpoints
        cv2.circle(frame, line_start, 5, self.line_color, -1)
        cv2.circle(frame, line_end, 5, self.line_color, -1)

        # Draw directional arrow at midpoint
        mid_x = (line_start[0] + line_end[0]) // 2
        mid_y = (line_start[1] + line_end[1]) // 2

        # Calculate perpendicular direction for arrow
        dx = line_end[0] - line_start[0]
        dy = line_end[1] - line_start[1]
        length = np.sqrt(dx**2 + dy**2)

        if length > 0:
            # Perpendicular vector (rotated 90 degrees)
            perp_dx = -dy / length * 30  # Arrow length
            perp_dy = dx / length * 30

            arrow_end = (int(mid_x + perp_dx), int(mid_y + perp_dy))

            # Draw arrow
            cv2.arrowedLine(frame, (mid_x, mid_y), arrow_end,
                          self.line_color, self.line_thickness, tipLength=0.3)

            # Label the direction
            label_pos = (int(mid_x + perp_dx * 1.5), int(mid_y + perp_dy * 1.5))
            cv2.putText(frame, "IN", label_pos,
                       self.font, self.font_scale, self.line_color, 2)

        return frame

    def draw_count_overlay(self, frame: np.ndarray,
                           count_in: int,
                           count_out: int,
                           fps: Optional[float] = None,
                           frame_number: Optional[int] = None) -> np.ndarray:
        """
        Draw count information overlay on frame.

        Args:
            frame: Input frame
            count_in: Number of people entering
            count_out: Number of people exiting
            fps: Current FPS (optional)
            frame_number: Current frame number (optional)

        Returns:
            Frame with count overlay
        """
        height, width = frame.shape[:2]

        # Create semi-transparent overlay
        overlay = frame.copy()

        # Draw background rectangle for counts
        padding = 20
        text_height = 40
        bg_height = text_height * 3 + padding * 2

        cv2.rectangle(overlay, (10, 10), (250, 10 + bg_height), (0, 0, 0), -1)

        # Blend with original frame
        alpha = 0.6
        frame = cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0)

        # Draw counts
        y_offset = 40

        # IN count (green)
        cv2.putText(frame, f"IN:  {count_in:4d}", (20, y_offset),
                   self.font, 0.8, self.in_count_color, 2)

        # OUT count (red)
        cv2.putText(frame, f"OUT: {count_out:4d}", (20, y_offset + text_height),
                   self.font, 0.8, self.out_count_color, 2)

        # NET count (white)
        net_count = count_in - count_out
        net_sign = "+" if net_count >= 0 else ""
        cv2.putText(frame, f"NET: {net_sign}{net_count:4d}", (20, y_offset + text_height * 2),
                   self.font, 0.8, self.text_color, 2)

        # Draw FPS and frame number at bottom
        if fps is not None or frame_number is not None:
            info_text = []
            if fps is not None:
                info_text.append(f"FPS: {fps:.1f}")
            if frame_number is not None:
                info_text.append(f"Frame: {frame_number}")

            info_str = " | ".join(info_text)

            # Background for info text
            text_size, _ = cv2.getTextSize(info_str, self.font, 0.5, 1)
            cv2.rectangle(frame,
                         (10, height - 30),
                         (20 + text_size[0], height - 10),
                         (0, 0, 0), -1)

            cv2.putText(frame, info_str, (15, height - 15),
                       self.font, 0.5, self.text_color, 1)

        return frame

    def draw_all(self, frame: np.ndarray,
                 tracks: List,
                 line_start: Tuple[int, int],
                 line_end: Tuple[int, int],
                 count_in: int,
                 count_out: int,
                 fps: Optional[float] = None,
                 frame_number: Optional[int] = None) -> np.ndarray:
        """
        Draw all visualization elements on frame.

        Args:
            frame: Input frame
            tracks: List of track objects
            line_start: Start point of counting line
            line_end: End point of counting line
            count_in: Number of people entering
            count_out: Number of people exiting
            fps: Current FPS (optional)
            frame_number: Current frame number (optional)

        Returns:
            Frame with all visualizations
        """
        # Make a copy to avoid modifying original
        output_frame = frame.copy()

        # Draw counting line
        output_frame = self.draw_counting_line(output_frame, line_start, line_end)

        # Draw tracks
        output_frame = self.draw_tracks(output_frame, tracks)

        # Draw count overlay
        output_frame = self.draw_count_overlay(output_frame, count_in, count_out,
                                               fps, frame_number)

        return output_frame

    def create_info_panel(self, width: int, height: int, info: Dict) -> np.ndarray:
        """
        Create an information panel with statistics.

        Args:
            width: Panel width
            height: Panel height
            info: Dictionary with information to display

        Returns:
            Info panel as image
        """
        panel = np.zeros((height, width, 3), dtype=np.uint8)

        y_offset = 30
        line_height = 35

        for key, value in info.items():
            text = f"{key}: {value}"
            cv2.putText(panel, text, (20, y_offset),
                       self.font, self.font_scale, self.text_color, 1)
            y_offset += line_height

        return panel
