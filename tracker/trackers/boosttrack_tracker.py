"""BoostTrack++ online tracking (Stanojevic and Risojevic, arXiv:2408.13003).

Adapted from vukasin-stanojevic/BoostTrack, revision fb5bfc3.
See docs/licenses/BoostTrack.txt for the upstream MIT license.
"""
import numpy as np
from scipy.special import softmax

from .basetrack import TrackState
from .camera_motion_compensation.cmc import GMC
from .classwise_tracker import ClasswiseTracker
from .matching import bbox_ious, linear_assignment
from .tracklet import Tracklet_w_reid


# 99th percentile of chi-square with four degrees of freedom.
MH_LIMIT = 13.2767


def _motion_similarity(distance):
    # Normalize across detections for each track, then zero improbable pairs.
    return np.where(distance > MH_LIMIT, 0., softmax(-np.minimum(distance, MH_LIMIT), axis=0))


def _shape_similarity(det_size, trk_size, corrected):
    delta = np.abs(det_size[:, None] - trk_size)
    scale = np.maximum(det_size[:, None], trk_size)
    # The published configuration uses width in both denominators. The
    # authors also provide --s_sim_corr to use the paper's height denominator.
    if not corrected:
        scale[..., 1] = scale[..., 0]
    return np.exp(-(delta / scale).sum(axis=2))


def _soft_biou(dets, tracks, confidence):
    """Eq. 7. Each pair's padding is determined by the track's confidence."""
    scale = (1. - confidence[:, None]) / 4
    d_size = dets[:, None, 2:] - dets[:, None, :2]
    t_size = tracks[:, 2:] - tracks[:, :2]
    d_pad = d_size * scale
    t_pad = t_size * (2 * scale)
    lo = np.maximum(dets[:, None, :2] - d_pad, tracks[:, :2] - t_pad)
    hi = np.minimum(dets[:, None, 2:] + d_pad, tracks[:, 2:] + t_pad)
    intersection = np.maximum(hi - lo, 0.).prod(axis=-1)
    total = (d_size + 2 * d_pad).prod(axis=-1) + (t_size + 2 * t_pad).prod(axis=-1)
    return intersection / (total - intersection)


def _boost_scores(boxes, scores, threshold, distance, similarity, misses):
    """DLO soft boost and varying threshold, followed by DUO local maxima."""
    boosted = np.maximum(scores, .65 * scores + .35 * similarity.max(axis=1) ** 1.5)
    cutoff = np.maximum(.8, .95 - misses * (.15 / 20))
    likely = (similarity > cutoff).any(axis=1)
    boosted[likely] = np.maximum(boosted[likely], threshold + 1e-5)

    # Far from all predictions, retain only the strongest low-score detection
    # in each overlapping neighborhood. Equal maxima are kept as in upstream.
    candidates = np.flatnonzero((distance.min(axis=1) > MH_LIMIT) & (boosted < threshold))
    if candidates.size:
        overlap = bbox_ious(boxes[candidates], boxes[candidates])
        stronger = boosted[candidates][None, :] > boosted[candidates][:, None]
        keep = ~((overlap > .3) & stronger).any(axis=1)
        boosted[candidates[keep]] = threshold + 1e-4
    return boosted


def _associate(iou, scores, confidence, distance, shape, appearance):
    """Detection-major cost matrix, with the official post-assignment IoU gate."""
    joint = scores[:, None] * confidence * (iou >= .3)
    similarity = iou + joint * (.5 * iou + .25 * shape) + .25 * _motion_similarity(distance)
    valid = iou >= .3
    if appearance is not None:
        similarity += 3. * appearance
        valid |= (iou >= .15) & (appearance >= .75)

    above = similarity > .3
    if above.sum(0).max() == 1 and above.sum(1).max() == 1:
        pairs = np.argwhere(above)
        unmatched = np.flatnonzero(~above.any(axis=1))
    else:
        pairs, unmatched, _ = linear_assignment(-similarity, thresh=np.inf)
    # Upstream assigns new IDs to unassigned detections before gate rejections.
    new = list(unmatched)
    matches = []
    for d, t in pairs:
        if valid[d, t]:
            matches.append((d, t))
        else:
            new.append(d)
    return matches, new


class _BoostTracklet(Tracklet_w_reid):
    def __init__(self, row, track_id, frame_id, feature):
        super().__init__(row[:4], row[4], int(row[5]), motion='boosttrack', feat=feature)
        self.track_id = track_id
        self.frame_id = self.start_frame = frame_id
        self.age = self.hit_streak = 0
        self.state = TrackState.Tracked

    def predict(self, warp=None):
        if warp is not None:
            corners = self.tlbr.reshape(2, 2) @ warp[:, :2].T + warp[:, 2]
            w, h = corners[1] - corners[0]
            if w > 0 and h > 0:
                self.kalman_filter.kf.x[:4] = [*corners.mean(axis=0), h, w / h]
        if self.time_since_update:
            self.hit_streak = 0
        super().predict()
        self.age += 1

    @property
    def confidence(self):
        return .9 ** (7 - self.age if self.age < 7 else self.time_since_update - 1)

    def correct(self, measurement, score, feature, frame_id, threshold):
        self.kalman_filter.update(measurement)
        self.frame_id = frame_id
        self.score = score
        self.hit_streak += 1
        self.time_since_update = 0
        self.state = TrackState.Tracked
        if feature is not None:
            trust = (score - threshold) / (1. - threshold)
            self.update_features(feature, alpha=1. - .05 * trust)


class BoostTrackPlusPlus(ClasswiseTracker):
    default_motion = 'boosttrack'
    min_hits = 3

    def __init__(self, args, frame_rate=30):
        super().__init__(args, frame_rate)
        self.threshold = args.conf_thresh
        self.correct_shape = getattr(args, 's_sim_corr', False)

    def _make_gmc(self, method):
        if method == 'ecc':
            return GMC(method='ecc', ecc_width=350)
        return super()._make_gmc(method)

    def _match(self, tracks, rows, frame):
        boxes = rows[:, :4].copy()
        boxes[:, 2:] += boxes[:, :2]
        scores = rows[:, 4]
        if tracks:
            predicted = np.stack([t.tlbr for t in tracks])
            confidence = np.array([t.confidence for t in tracks])
            misses = np.array([t.time_since_update - 1 for t in tracks])
            z = np.stack([_BoostTracklet.tlwh_to_xyha(row[:4]) for row in rows])
            distance = np.column_stack([t.kalman_filter.gating_distance(z) for t in tracks])
            shape = _shape_similarity(rows[:, 2:4], predicted[:, 2:] - predicted[:, :2],
                                      self.correct_shape)
            rich = (_soft_biou(boxes, predicted, confidence) + shape + _motion_similarity(distance)) / 3
            scores = _boost_scores(boxes, scores, self.threshold, distance, rich, misses)

        keep = scores >= self.threshold
        if not keep.any():
            return
        rows = rows[keep]
        rows[:, 4] = scores[keep]
        features = self.embeddings(frame, rows[:, :4]) if self.with_reid else [None] * len(rows)
        unmatched = range(len(rows))
        if tracks:
            appearance = None
            if self.with_reid:
                appearance = features @ np.stack([t.smooth_feat for t in tracks]).T
            # Recompute the Mahalanobis softmax over surviving detections only.
            pairs, unmatched = _associate(bbox_ious(boxes[keep], predicted), rows[:, 4], confidence,
                                          distance[keep], shape[keep], appearance)
            measurements = z[keep]
            for d, t in pairs:
                tracks[t].correct(measurements[d], rows[d, 4], features[d], self.frame_id, self.threshold)
        for d in unmatched:
            if rows[d, 4] >= self.init_thresh:
                tracks.append(_BoostTracklet(rows[d], next(self._ids), self.frame_id, features[d]))

    def _update_class(self, category, rows, frame, warp):
        tracks = self._pools.setdefault(category, [])
        for track in tracks:
            track.predict(warp)
        # Do not let invalid size predictions enter the similarity normalizers.
        valid = []
        for track in tracks:
            if np.isfinite(track.tlwh).all() and (track.tlwh[2:] > 0).all():
                valid.append(track)
            else:
                track.mark_removed()
                self.removed_tracklets.append(track)
        if len(rows):
            self._match(valid, rows, frame)

        active, lost = [], []
        for track in valid:
            if track.time_since_update > self.max_time_lost:
                track.mark_removed()
                self.removed_tracklets.append(track)
            elif track.time_since_update:
                track.mark_lost()
                lost.append(track)
            else:
                track.is_activated = self.frame_id <= self.min_hits or track.hit_streak >= self.min_hits
                active.append(track)
        self._pools[category] = [t for t in valid if t.state != TrackState.Removed]
        return active, lost
