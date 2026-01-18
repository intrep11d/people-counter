"""Kalman filter for object tracking state prediction."""

import numpy as np
from filterpy.kalman import KalmanFilter


class KalmanBoxTracker:
    """
    Kalman filter for tracking bounding boxes in image space.

    State vector: [x, y, s, r, vx, vy, vs]
    where:
        x, y: center coordinates
        s: scale (area)
        r: aspect ratio (width/height)
        vx, vy, vs: velocities
    """

    count = 0  # Track count for generating unique IDs

    def __init__(self, bbox):
        """
        Initialize Kalman filter with initial bounding box.

        Args:
            bbox: Initial bounding box as (x1, y1, x2, y2)
        """
        # Define constant velocity model
        # State dimension: 7 (x, y, s, r, vx, vy, vs)
        # Measurement dimension: 4 (x, y, s, r)
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        # State transition matrix (constant velocity model)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],  # x = x + vx
            [0, 1, 0, 0, 0, 1, 0],  # y = y + vy
            [0, 0, 1, 0, 0, 0, 1],  # s = s + vs
            [0, 0, 0, 1, 0, 0, 0],  # r = r (constant)
            [0, 0, 0, 0, 1, 0, 0],  # vx = vx
            [0, 0, 0, 0, 0, 1, 0],  # vy = vy
            [0, 0, 0, 0, 0, 0, 1]   # vs = vs
        ])

        # Measurement function (we observe x, y, s, r)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])

        # Measurement uncertainty
        self.kf.R[2:, 2:] *= 10.0  # Higher uncertainty for scale and aspect ratio

        # Process uncertainty (higher values = trust measurements more)
        self.kf.P[4:, 4:] *= 1000.0  # High uncertainty for initial velocities
        self.kf.P *= 10.0

        # Process noise
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        # Initialize state with first measurement
        self.kf.x[:4] = self._convert_bbox_to_z(bbox)

        # Tracking variables
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox):
        """
        Update the state with observed bounding box.

        Args:
            bbox: Observed bounding box as (x1, y1, x2, y2)
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._convert_bbox_to_z(bbox))

    def predict(self):
        """
        Advance state by one time step and return predicted bounding box.

        Returns:
            Predicted bounding box as (x1, y1, x2, y2)
        """
        # Prevent negative scale
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] *= 0.0

        self.kf.predict()
        self.age += 1

        if self.time_since_update > 0:
            self.hit_streak = 0

        self.time_since_update += 1
        self.history.append(self._convert_x_to_bbox(self.kf.x))

        return self.history[-1]

    def get_state(self):
        """
        Return current bounding box estimate.

        Returns:
            Current bounding box as (x1, y1, x2, y2)
        """
        return self._convert_x_to_bbox(self.kf.x)

    @staticmethod
    def _convert_bbox_to_z(bbox):
        """
        Convert bounding box [x1, y1, x2, y2] to measurement [x, y, s, r].

        Args:
            bbox: Bounding box as (x1, y1, x2, y2)

        Returns:
            Measurement vector as [x, y, s, r]
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        x = x1 + w / 2.0
        y = y1 + h / 2.0
        s = w * h  # Scale (area)
        r = w / float(h) if h > 0 else 1.0  # Aspect ratio
        return np.array([x, y, s, r]).reshape((4, 1))

    @staticmethod
    def _convert_x_to_bbox(x, score=None):
        """
        Convert state [x, y, s, r, ...] to bounding box [x1, y1, x2, y2].

        Args:
            x: State vector
            score: Optional confidence score

        Returns:
            Bounding box as (x1, y1, x2, y2) or (x1, y1, x2, y2, score)
        """
        w = np.sqrt(x[2] * x[3])
        h = x[2] / w
        x1 = x[0] - w / 2.0
        y1 = x[1] - h / 2.0
        x2 = x[0] + w / 2.0
        y2 = x[1] + h / 2.0

        if score is None:
            return np.array([x1, y1, x2, y2]).reshape((1, 4))
        else:
            return np.array([x1, y1, x2, y2, score]).reshape((1, 5))


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    """
    Associate detections to tracked objects using IoU.

    Args:
        detections: List of detections as (x1, y1, x2, y2, score)
        trackers: List of tracker predictions as (x1, y1, x2, y2)
        iou_threshold: Minimum IoU for a valid match

    Returns:
        matches: Matched indices as (detection_idx, tracker_idx)
        unmatched_detections: Indices of unmatched detections
        unmatched_trackers: Indices of unmatched trackers
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0,), dtype=int)

    iou_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)

    for d, det in enumerate(detections):
        for t, trk in enumerate(trackers):
            iou_matrix[d, t] = iou(det[:4], trk[:4])

    # Use Hungarian algorithm for optimal assignment
    from scipy.optimize import linear_sum_assignment
    matched_indices = linear_sum_assignment(-iou_matrix)
    matched_indices = np.array(list(zip(*matched_indices)))

    # Handle empty matches case - ensure 2D array
    if len(matched_indices) == 0:
        matched_indices = np.empty((0, 2), dtype=int)

    unmatched_detections = []
    for d in range(len(detections)):
        if len(matched_indices) == 0 or d not in matched_indices[:, 0]:
            unmatched_detections.append(d)

    unmatched_trackers = []
    for t in range(len(trackers)):
        if len(matched_indices) == 0 or t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)

    # Filter out matched with low IoU
    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))

    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


def iou(bb_test, bb_gt):
    """
    Calculate IoU (Intersection over Union) between two bounding boxes.

    Args:
        bb_test: First bounding box as (x1, y1, x2, y2)
        bb_gt: Second bounding box as (x1, y1, x2, y2)

    Returns:
        IoU value between 0 and 1
    """
    xx1 = np.maximum(bb_test[0], bb_gt[0])
    yy1 = np.maximum(bb_test[1], bb_gt[1])
    xx2 = np.minimum(bb_test[2], bb_gt[2])
    yy2 = np.minimum(bb_test[3], bb_gt[3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)

    intersection = w * h
    area_a = (bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1])
    area_b = (bb_gt[2] - bb_gt[0]) * (bb_gt[3] - bb_gt[1])
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union
