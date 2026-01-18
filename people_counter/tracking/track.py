"""Track data structure for representing tracked objects."""

from typing import List, Tuple, Optional
from collections import deque
from people_counter.tracking.kalman_filter import KalmanBoxTracker


class Track:
    """Represents a tracked object across multiple frames."""

    def __init__(self, detection: Tuple[int, int, int, int, float], track_id: int, max_trajectory_length: int = 30):
        """
        Initialize a new track.

        Args:
            detection: Initial detection as (x1, y1, x2, y2, confidence)
            track_id: Unique track ID
            max_trajectory_length: Maximum number of positions to store
        """
        self.track_id = track_id
        self.kf = KalmanBoxTracker(detection[:4])
        self.max_trajectory_length = max_trajectory_length

        # Trajectory history (center points)
        self.trajectory = deque(maxlen=max_trajectory_length)
        center = self._get_center(detection[:4])
        self.trajectory.append(center)

        # Tracking state
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.hit_streak = 1

        # Confidence
        self.confidence = detection[4] if len(detection) > 4 else 1.0

        # Crossing state (for line crossing detection)
        self.crossing_state = 'NOT_CROSSED'
        self.last_crossing_frame = -1

    def predict(self):
        """Predict next state using Kalman filter."""
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1

        if self.time_since_update > 0:
            self.hit_streak = 0

    def update(self, detection: Tuple[int, int, int, int, float]):
        """
        Update track with new detection.

        Args:
            detection: New detection as (x1, y1, x2, y2, confidence)
        """
        self.kf.update(detection[:4])
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0

        # Update confidence
        self.confidence = detection[4] if len(detection) > 4 else 1.0

        # Update trajectory
        center = self._get_center(detection[:4])
        self.trajectory.append(center)

    def get_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        """
        Get current bounding box estimate.

        Returns:
            Bounding box as (x1, y1, x2, y2) or None if invalid
        """
        bbox = self.kf.get_state()[0]

        # Validate bbox
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return None

        return tuple(bbox)

    def get_center(self) -> Optional[Tuple[float, float]]:
        """
        Get current center position.

        Returns:
            Center point as (x, y) or None if no trajectory
        """
        if len(self.trajectory) > 0:
            return self.trajectory[-1]

        bbox = self.get_bbox()
        if bbox is not None:
            return self._get_center(bbox)

        return None

    def get_previous_center(self) -> Optional[Tuple[float, float]]:
        """
        Get previous center position.

        Returns:
            Previous center point as (x, y) or None if not available
        """
        if len(self.trajectory) >= 2:
            return self.trajectory[-2]
        return None

    def is_confirmed(self, min_hits: int = 3) -> bool:
        """
        Check if track is confirmed (has enough hits).

        Args:
            min_hits: Minimum number of hits required

        Returns:
            True if track is confirmed
        """
        return self.hits >= min_hits

    def is_deleted(self, max_age: int = 30) -> bool:
        """
        Check if track should be deleted.

        Args:
            max_age: Maximum age without updates

        Returns:
            True if track should be deleted
        """
        return self.time_since_update > max_age

    def mark_missed(self):
        """Mark that this track was not matched in current frame."""
        self.time_since_update += 1
        self.hit_streak = 0

    @staticmethod
    def _get_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
        """
        Calculate center point of bounding box.

        Args:
            bbox: Bounding box as (x1, y1, x2, y2)

        Returns:
            Center point as (x, y)
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        return (cx, cy)

    def get_trajectory_list(self, length: Optional[int] = None) -> List[Tuple[float, float]]:
        """
        Get trajectory as list.

        Args:
            length: Number of recent positions to return (None = all)

        Returns:
            List of (x, y) positions
        """
        if length is None:
            return list(self.trajectory)
        else:
            return list(self.trajectory)[-length:]

    def __repr__(self) -> str:
        """String representation of track."""
        bbox = self.get_bbox()
        bbox_str = f"({bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f})" if bbox else "None"
        return (f"Track(id={self.track_id}, bbox={bbox_str}, "
                f"hits={self.hits}, age={self.age}, "
                f"time_since_update={self.time_since_update})")
