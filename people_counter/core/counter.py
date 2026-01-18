"""Line crossing detection and bidirectional people counter."""

from typing import Tuple, List, Dict, Optional
from datetime import datetime
from people_counter.tracking.track import Track
from people_counter.utils import geometry


class CrossingEvent:
    """Represents a single line crossing event."""

    def __init__(self, track_id: int, direction: str, position: Tuple[float, float],
                 frame_number: int, timestamp: Optional[datetime] = None):
        """
        Initialize crossing event.

        Args:
            track_id: ID of the track that crossed
            direction: Direction of crossing ('in' or 'out')
            position: Position where crossing occurred (x, y)
            frame_number: Frame number when crossing occurred
            timestamp: Timestamp of crossing (defaults to current time)
        """
        self.track_id = track_id
        self.direction = direction
        self.position = position
        self.frame_number = frame_number
        self.timestamp = timestamp if timestamp else datetime.now()

    def to_dict(self) -> dict:
        """Convert to dictionary for logging."""
        return {
            'track_id': self.track_id,
            'direction': self.direction,
            'position': self.position,
            'frame_number': self.frame_number,
            'timestamp': self.timestamp.isoformat()
        }

    def __repr__(self) -> str:
        """String representation."""
        return (f"CrossingEvent(track_id={self.track_id}, direction={self.direction}, "
                f"frame={self.frame_number})")


class PeopleCounter:
    """Bidirectional people counter using line crossing detection."""

    def __init__(self, config, line_start: Optional[Tuple[int, int]] = None,
                 line_end: Optional[Tuple[int, int]] = None):
        """
        Initialize people counter.

        Args:
            config: Configuration object
            line_start: Start point of counting line (overrides config)
            line_end: End point of counting line (overrides config)
        """
        self.config = config

        # Get counting line from parameters or config
        if line_start is not None and line_end is not None:
            self.line_start = line_start
            self.line_end = line_end
        else:
            self.line_start = tuple(config.get('counting_line.start_point', [100, 300]))
            self.line_end = tuple(config.get('counting_line.end_point', [700, 300]))

        # Counting parameters
        self.cooldown_frames = config.get('counting_line.cooldown_frames', 30)
        self.min_distance_threshold = config.get('counting_line.min_distance_threshold', 50)

        # Counting state
        self.count_in = 0
        self.count_out = 0
        self.track_states = {}  # track_id -> crossing state info
        self.crossing_events = []  # List of all crossing events
        self.frame_number = 0

        print(f"[Counter] Initialized with line from {self.line_start} to {self.line_end}")
        print(f"[Counter] Cooldown: {self.cooldown_frames} frames, "
              f"Min distance: {self.min_distance_threshold}px")

    def update(self, tracks: List[Track], frame_number: int):
        """
        Update counter with current tracks.

        Args:
            tracks: List of confirmed Track objects
            frame_number: Current frame number
        """
        self.frame_number = frame_number

        for track in tracks:
            self._check_crossing(track)

    def _check_crossing(self, track: Track):
        """
        Check if track has crossed the counting line.

        Args:
            track: Track object to check
        """
        track_id = track.track_id

        # Get current and previous positions
        current_pos = track.get_center()
        previous_pos = track.get_previous_center()

        if current_pos is None or previous_pos is None:
            return

        # Initialize track state if not exists
        if track_id not in self.track_states:
            self.track_states[track_id] = {
                'state': 'NOT_CROSSED',
                'last_crossing_frame': -1,
                'initial_side': self._get_side(current_pos)
            }

        track_state = self.track_states[track_id]

        # Check cooldown
        frames_since_crossing = self.frame_number - track_state['last_crossing_frame']
        if frames_since_crossing < self.cooldown_frames:
            return  # Still in cooldown period

        # Check if trajectory crosses line
        if geometry.segments_intersect(previous_pos, current_pos,
                                      self.line_start, self.line_end):

            # Determine crossing direction
            direction = geometry.get_crossing_direction(
                previous_pos, current_pos,
                self.line_start, self.line_end
            )

            if direction != 0:
                # Get intersection point
                intersection = geometry.line_intersection_point(
                    previous_pos, current_pos,
                    self.line_start, self.line_end
                )

                if intersection is not None:
                    # Determine if entering or exiting
                    if direction == 1:
                        crossing_direction = 'in'
                        self.count_in += 1
                    else:
                        crossing_direction = 'out'
                        self.count_out += 1

                    # Record crossing event
                    event = CrossingEvent(
                        track_id=track_id,
                        direction=crossing_direction,
                        position=intersection,
                        frame_number=self.frame_number
                    )
                    self.crossing_events.append(event)

                    # Update track state
                    track_state['state'] = 'CROSSED'
                    track_state['last_crossing_frame'] = self.frame_number

                    print(f"[Counter] Track {track_id} crossed {crossing_direction.upper()} "
                          f"at frame {self.frame_number} (IN:{self.count_in}, OUT:{self.count_out})")

        # Reset state if track moves far from line
        else:
            distance = geometry.point_to_line_distance(
                current_pos, self.line_start, self.line_end
            )

            if distance > self.min_distance_threshold and track_state['state'] == 'CROSSED':
                track_state['state'] = 'NOT_CROSSED'

    def _get_side(self, point: Tuple[float, float]) -> int:
        """
        Determine which side of the line a point is on.

        Args:
            point: Point as (x, y)

        Returns:
            1 if on positive side, -1 if on negative side
        """
        cross = geometry.cross_product(self.line_start, self.line_end, point)
        return 1 if cross >= 0 else -1

    def get_counts(self) -> Tuple[int, int, int]:
        """
        Get current counts.

        Returns:
            Tuple of (count_in, count_out, net_count)
        """
        net_count = self.count_in - self.count_out
        return self.count_in, self.count_out, net_count

    def get_crossing_events(self) -> List[CrossingEvent]:
        """
        Get all crossing events.

        Returns:
            List of CrossingEvent objects
        """
        return self.crossing_events

    def get_recent_crossings(self, n: int = 10) -> List[CrossingEvent]:
        """
        Get most recent crossing events.

        Args:
            n: Number of recent events to return

        Returns:
            List of most recent CrossingEvent objects
        """
        return self.crossing_events[-n:]

    def set_counting_line(self, line_start: Tuple[int, int], line_end: Tuple[int, int]):
        """
        Update counting line position.

        Args:
            line_start: New start point (x, y)
            line_end: New end point (x, y)
        """
        self.line_start = line_start
        self.line_end = line_end
        print(f"[Counter] Line updated to {self.line_start} -> {self.line_end}")

    def reset(self):
        """Reset counter to initial state."""
        self.count_in = 0
        self.count_out = 0
        self.track_states = {}
        self.crossing_events = []
        self.frame_number = 0
        print("[Counter] Counter reset")

    def get_statistics(self) -> dict:
        """
        Get counting statistics.

        Returns:
            Dictionary with statistics
        """
        in_events = [e for e in self.crossing_events if e.direction == 'in']
        out_events = [e for e in self.crossing_events if e.direction == 'out']

        return {
            'total_in': self.count_in,
            'total_out': self.count_out,
            'net_count': self.count_in - self.count_out,
            'total_crossings': len(self.crossing_events),
            'in_crossings': len(in_events),
            'out_crossings': len(out_events),
            'unique_tracks': len(set(e.track_id for e in self.crossing_events)),
            'frames_processed': self.frame_number
        }

    def __repr__(self) -> str:
        """String representation of counter."""
        return (f"PeopleCounter(IN={self.count_in}, OUT={self.count_out}, "
                f"NET={self.count_in - self.count_out})")
