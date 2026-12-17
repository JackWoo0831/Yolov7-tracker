"""ARC-SORT 0.1.1 online core, adapted to the project's detector and ReID APIs."""
from .basetrack import BaseTrack, TrackState
from .classwise_tracker import ClasswiseTracker


class _Embeddings:
    """ARC-SORT requests xyxy crops only for the high-confidence association."""

    def __init__(self, tracker):
        self.tracker = tracker

    def has_cache(self):
        return False

    def compute_embeddings(self, frame, boxes):
        tlwh = boxes.copy()
        tlwh[:, 2:] -= tlwh[:, :2]
        return self.tracker.embeddings(frame, tlwh)


class _ARCTrack(BaseTrack):
    """Expose an ARC identity without running a second Kalman filter."""

    def __init__(self, track_id, category, frame_id):
        self.track_id = track_id
        self.category = category
        self.start_frame = frame_id

    @property
    def tlwh(self):
        return self.tlbr_to_tlwh(self._box)

    def sync(self, source, frame_id, output):
        self.time_since_update = source.time_since_update
        self.frame_id = frame_id - self.time_since_update
        self.score = float(source.confidence)
        self.is_activated = output is not None
        self._box = source.get_state() if output is None else output.copy()
        self.state = TrackState.Lost if self.time_since_update else TrackState.Tracked


class ARCSortTracker(ClasswiseTracker):
    default_motion = 'imm'

    def __init__(self, args, frame_rate=30):
        try:
            from arcsort import ARCTracker
            from arcsort.configs import load_preset
        except ImportError as exc:
            raise ImportError('ARC-SORT requires Python >= 3.10 and pip install arcsort==0.1.1') from exc

        self._engine_cls = ARCTracker
        self.config = load_preset(getattr(args, 'arcsort_preset', 'sportsmot'))
        super().__init__(args, frame_rate)
        self.config.update(
            track_high_thresh=args.conf_thresh, track_low_thresh=args.conf_thresh_low,
            new_track_thresh=self.init_thresh, track_buffer=self.max_time_lost,
            output_box=getattr(args, 'arcsort_output_box', 'detection'),
            use_cmc=self.gmc is not None, use_reid=self.with_reid,
        )
        # The preset's deferred ID arbitration relies on appearance evidence.
        if not self.with_reid:
            self.config['arbitration']['enabled'] = False

    def _make_gmc(self, method):
        if method == 'sparse':
            from arcsort.cmc import CameraMotionCompensator
            return CameraMotionCompensator(self.config['cmc'])
        return super()._make_gmc(method)

    def _update_class(self, category, rows, frame, warp):
        if category not in self._pools:
            engine = self._engine_cls(self.config)
            # Warm-up is measured from the start of the video, even for late classes.
            engine.frame_count = self.frame_id - 1
            if self.with_reid:
                engine.embedding_computer = _Embeddings(self)
            self._pools[category] = engine, {}
        engine, views = self._pools[category]
        rows[:, 2:4] += rows[:, :2]
        results = engine.update(rows, frame=frame, cmc_affine=warp)
        # Reported IDs are one-based. Preserve the backend's identity swaps by
        # mapping IDs after arbitration rather than following Python objects.
        boxes = {int(row[4]) - 1: row[:4] for row in results}
        current = {t.track_id for t in engine.tracks}
        for local_id in views.keys() - current:
            expired = views.pop(local_id)
            expired.mark_removed()
            self.removed_tracklets.append(expired)

        active, lost = [], []
        for source in engine.tracks:
            key = source.track_id
            if key not in views:
                views[key] = _ARCTrack(next(self._ids), category, self.frame_id)
            view = views[key]
            view.sync(source, self.frame_id, boxes.get(key))
            (lost if view.time_since_update else active).append(view)
        # The online interface does not consume the diagnostic event stream.
        engine.pop_ambiguity_events()
        return active, lost
