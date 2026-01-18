"""SORT (Simple Online and Realtime Tracking) algorithm implementation."""

import numpy as np
from typing import List, Tuple
from people_counter.tracking.track import Track
from people_counter.tracking.kalman_filter import associate_detections_to_trackers


class SORTTracker:
    """SORT tracker for multi-object tracking."""

    def __init__(self, config):
        """
        Initialize SORT tracker.

        Args:
            config: Configuration object with tracking settings
        """
        self.config = config
        self.max_age = config.get('tracking.max_age', 30)
        self.min_hits = config.get('tracking.min_hits', 3)
        self.iou_threshold = config.get('tracking.iou_threshold', 0.3)
        self.trajectory_length = config.get('tracking.trajectory_length', 30)

        self.tracks = []
        self.track_id_count = 0
        self.frame_count = 0

        print(f"[SORT] Initialized with max_age={self.max_age}, "
              f"min_hits={self.min_hits}, iou_threshold={self.iou_threshold}")

    def update(self, detections: List[Tuple[int, int, int, int, float]]) -> List[Track]:
        """
        Update tracker with new detections.

        Args:
            detections: List of detections as (x1, y1, x2, y2, confidence)

        Returns:
            List of active Track objects
        """
        self.frame_count += 1

        # Get predicted locations from existing trackers
        trks = np.zeros((len(self.tracks), 5))
        to_del = []

        for t, track in enumerate(self.tracks):
            pos = track.kf.predict()[0]
            trks[t] = [pos[0], pos[1], pos[2], pos[3], 0]

            if np.any(np.isnan(pos)):
                to_del.append(t)

        # Remove tracks with NaN values
        for t in reversed(to_del):
            self.tracks.pop(t)
            trks = np.delete(trks, t, axis=0)

        # Convert detections to numpy array
        if len(detections) > 0:
            dets = np.array(detections)
        else:
            dets = np.empty((0, 5))

        # Associate detections to trackers
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, trks, self.iou_threshold
        )

        # Update matched trackers with assigned detections
        for m in matched:
            self.tracks[m[1]].update(dets[m[0], :])

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            track = Track(dets[i, :], self.track_id_count, self.trajectory_length)
            self.tracks.append(track)
            self.track_id_count += 1

        # Mark unmatched tracks as missed
        for i in unmatched_trks:
            self.tracks[i].mark_missed()

        # Remove dead tracks
        self.tracks = [t for t in self.tracks if not t.is_deleted(self.max_age)]

        # Return confirmed tracks
        return [t for t in self.tracks if t.is_confirmed(self.min_hits)]

    def get_all_tracks(self) -> List[Track]:
        """
        Get all active tracks (including unconfirmed).

        Returns:
            List of all Track objects
        """
        return self.tracks

    def get_confirmed_tracks(self) -> List[Track]:
        """
        Get only confirmed tracks.

        Returns:
            List of confirmed Track objects
        """
        return [t for t in self.tracks if t.is_confirmed(self.min_hits)]

    def get_track_by_id(self, track_id: int) -> Track:
        """
        Get track by ID.

        Args:
            track_id: Track ID to search for

        Returns:
            Track object or None if not found
        """
        for track in self.tracks:
            if track.track_id == track_id:
                return track
        return None

    def get_track_count(self) -> int:
        """
        Get number of active tracks.

        Returns:
            Number of active tracks
        """
        return len(self.tracks)

    def get_confirmed_track_count(self) -> int:
        """
        Get number of confirmed tracks.

        Returns:
            Number of confirmed tracks
        """
        return len(self.get_confirmed_tracks())

    def reset(self):
        """Reset tracker to initial state."""
        self.tracks = []
        self.track_id_count = 0
        self.frame_count = 0
        print("[SORT] Tracker reset")

    def __repr__(self) -> str:
        """String representation of tracker."""
        return (f"SORTTracker(tracks={len(self.tracks)}, "
                f"confirmed={self.get_confirmed_track_count()}, "
                f"frame={self.frame_count})")
