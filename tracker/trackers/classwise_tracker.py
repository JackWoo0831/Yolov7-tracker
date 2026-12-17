"""Shared online tracking loop for single-class algorithms on multi-class input."""
from collections import defaultdict
from itertools import count

import numpy as np

from .basetracker import BaseTracker
from .camera_motion_compensation.cmc import GMC
from .reid_models.engine import load_reid_model


class ClasswiseTracker(BaseTracker):
    uses_low_scores = True

    def __init__(self, args, frame_rate=30):
        super().__init__(args, frame_rate)
        if self.motion != self.default_motion:
            raise ValueError(f'{type(self).__name__} requires --kalman_format {self.default_motion}')
        if not 0 <= args.conf_thresh_low <= args.conf_thresh < 1:
            raise ValueError('Expected 0 <= conf_thresh_low <= conf_thresh < 1')
        self._ids = count(1)
        self._pools = {}
        self.with_reid = args.reid
        if self.with_reid:
            self.reid_model = load_reid_model(
                args.reid_model, args.reid_model_path, device=args.device,
                trt=args.trt, crop_size=args.reid_crop_size)
            if hasattr(self.reid_model, 'eval'):
                self.reid_model.eval()
        self.gmc = self._make_gmc(args.cmc_method.lower())

    def _make_gmc(self, method):
        if method == 'none':
            return None
        if method not in ('orb', 'sift', 'ecc'):
            raise ValueError(f'Unsupported camera motion method: {method}')
        return GMC(method=method)

    def embeddings(self, frame, boxes):
        features = self.get_feature(boxes, frame, crop_size=self.args.reid_crop_size)
        features = np.asarray(features, dtype=np.float32).reshape(len(boxes), -1)
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        return features / np.maximum(norms, 1e-12)

    def update(self, output_results, img, ori_img):
        """Process original-resolution [left, top, width, height, score, class] rows."""
        rows = np.asarray(output_results, dtype=float)
        if not rows.size:
            rows = np.empty((0, 6))
        if rows.ndim != 2 or rows.shape[1] != 6:
            raise ValueError('Expected an N x 6 array of tlwh, score and class')
        keep = (np.isfinite(rows).all(axis=1) & (rows[:, 2:4] > 0).all(axis=1)
                & (rows[:, 4] >= self.detector_thresh))
        if self.with_reid and keep.any():
            if ori_img is None:
                raise ValueError('ReID requires the original BGR frame')
            # Discard empty crops before the shared OpenCV resize step.
            size = np.asarray(ori_img.shape[1::-1])
            lo = np.maximum(0, np.rint(rows[:, :2]))
            hi = np.minimum(size, np.rint(rows[:, :2] + rows[:, 2:4]))
            keep &= (hi > lo).all(axis=1)
        rows = rows[keep]

        # Estimate camera motion once, including on frames with no detections.
        warp = None
        if self.gmc is not None and ori_img is not None:
            if isinstance(self.gmc, GMC):
                warp = self.gmc.apply(ori_img, rows[:, :4])
            else:
                warp = self.gmc.apply(ori_img)
        self.frame_id += 1
        groups = defaultdict(list)
        for idx, category in enumerate(rows[:, 5]):
            groups[int(category)].append(idx)

        self.tracked_tracklets = []
        self.lost_tracklets = []
        # A missing class still needs a prediction and a miss on this frame.
        for category in sorted(self._pools.keys() | groups.keys()):
            active, lost = self._update_class(category, rows[groups[category]], ori_img, warp)
            self.tracked_tracklets.extend(active)
            self.lost_tracklets.extend(lost)
            if not active and not lost:
                self._pools.pop(category, None)
        return [t for t in self.tracked_tracklets if t.is_activated]
