"""Run from the project root with python -m unittest discover -s tests."""
import sys
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tracker"))

from trackers.botsort_tracker import BotTracker
from trackers.byte_tracker import ByteTracker
from trackers.c_biou_tracker import C_BIoUTracker
from trackers.camera_motion_compensation.cmc import GMC
from trackers.deepsort_tracker import DeepSortTracker
from trackers.fast_tracker import FastTracker
from trackers.hybridsort_tracker import HybridSortTracker
from trackers.improassoc_tracker import ImproAssocTracker
from trackers.matching import angle_distance, observation_centric_association_w_reid
from trackers.ocsort_tracker import OCSortTracker
from trackers.sort_tracker import SortTracker
from trackers.sparse_tracker import SparseTracker
from trackers.strongsort_tracker import StrongSortTracker
from trackers.tracklet import (BotKalman, ByteKalman, HybridSORTKalman, NSAKalman,
                              OCSORTKalman, TrackTrackKalman, Tracklet_w_velocity)
from trackers.tracktrack_tracker import TrackTrackTracker
from trackers.ucmc_tracker import UCMCTracker


def tracker(cls, reid=False, fps=30):
    args = SimpleNamespace(
        kalman_format="default", track_buffer=3, reid=reid, init_thresh=.6,
        conf_thresh=.5, conf_thresh_low=.1, cmc_method="none",
        cam_param_file=ROOT / "tracker/cam_param_files/uavdt/M0101.txt",
        fuse_detection_score=True, trt=False, reid_model="mock",
        reid_model_path="", device="cpu", reid_crop_size=[128, 64])
    with patch(cls.__module__ + ".load_reid_model", create=True):
        obj = cls(args, frame_rate=fps)
    obj.get_feature = lambda tlwhs, **kw: np.ones((len(tlwhs), 4))
    return obj


def step(obj, *pairs):
    boxes = [[x, 100, 40, 80, score, 1] for x, score in pairs]
    return obj.update(np.asarray(boxes, dtype=float).reshape(-1, 6), None, None)


class FilterTests(unittest.TestCase):
    def test_innovation_covariance(self):
        for cls in (ByteKalman, NSAKalman, BotKalman):
            with self.subTest(cls=cls):
                model = cls()
                bot = cls is BotKalman
                z = np.array([120., 80., 40. if bot else .5, 80.])
                model.initialize(z)
                model.predict()
                delta = np.array([3., 4., .05, 1.])
                noise = [2., 4., 2., 4.] if bot else [4., 4., .1, 4.]
                S = model.kf.P[:4, :4] + np.diag(np.square(noise))
                for n in (2, 4):
                    expected = delta[:n] @ np.linalg.solve(S[:n, :n], delta[:n])
                    actual = model.gating_distance(np.array([z, z + delta]), only_position=n == 2)
                    np.testing.assert_allclose(actual, [0., expected])

    def test_noise_scaling(self):
        for cls, size, expected in [(NSAKalman, .5, 1.), (TrackTrackKalman, 40., 4.)]:
            model = cls()
            z = np.array([100., 100., size, 80.])
            model.initialize(z)
            if cls is TrackTrackKalman:
                self.assertEqual(model.kf.P[4, 4], 400. ** 2)
            model.predict()
            prior = model.kf.P[1, 1]
            model.update(z, .75)
            self.assertAlmostEqual(model.kf.S[1, 1] - prior, expected)

    def test_replay_matches_one_update_per_frame(self):
        for cls in (OCSORTKalman, HybridSORTKalman):
            with self.subTest(cls=cls):
                def box(i):
                    w, h = 40. + i, 80. - i
                    score = [.6 + .02 * i] if cls is HybridSORTKalman else []
                    return np.array([100. + i, 80., w * h, *score, w / h])
                actual, reference = cls(), cls()
                for model in (actual, reference):
                    model.initialize(box(0))
                for i in range(1, 8):
                    actual.predict()
                    reference.predict()
                    actual.update(None if i in (1, 2, 5, 6) else box(i))
                    reference.update(box(i))
                    if i in (3, 4, 7):
                        np.testing.assert_allclose(actual.kf.x, reference.kf.x, atol=1e-9)
                        np.testing.assert_allclose(actual.kf.P, reference.kf.P, atol=1e-9)

    def test_ground_projection_jacobian(self):
        obj = tracker(UCMCTracker, fps=25)
        det = obj.new_track([450, 200, 40, 100], .9, 1)
        self.assertAlmostEqual(det.kalman_filter.kf.F[0, 1], .04)
        def project(uv):
            point = det.InvA @ np.r_[uv, 1.]
            return point[:2] / point[2]
        uv = np.array([470., 300.])
        jac = np.column_stack([(project(uv + d) - project(uv - d)) / .002
                               for d in .001 * np.eye(2)])
        np.testing.assert_allclose(det.sigma_ground_xy, jac @ (25 * np.eye(2)) @ jac.T,
                                   rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(det.tlwh, [450, 200, 40, 100])


class AssociationTests(unittest.TestCase):
    def test_lifecycle(self):
        for cls in (SortTracker, DeepSortTracker, StrongSortTracker, ByteTracker, BotTracker,
                    C_BIoUTracker, OCSortTracker, HybridSortTracker, SparseTracker, UCMCTracker,
                    FastTracker, TrackTrackTracker, ImproAssocTracker):
            with self.subTest(cls=cls):
                obj = tracker(cls)
                low = cls not in (SortTracker, DeepSortTracker, StrongSortTracker, C_BIoUTracker)
                self.assertEqual(obj.detector_thresh, .1 if low else .5)
                for i in range(3):
                    tracks = step(obj, (100 + i, .9))
                first = tracks[0].track_id
                if low:
                    self.assertEqual(step(obj, (103, .3))[0].track_id, first)
                step(obj)
                if cls in (OCSortTracker, HybridSortTracker):
                    self.assertEqual(obj.lost_tracklets[0].kalman_filter.missing, 1)
                tr = step(obj, (105, .9))[0]
                self.assertEqual(tr.track_id, first)
                self.assertEqual(tr.time_since_update, 0)
                if cls in (OCSortTracker, HybridSortTracker):
                    self.assertEqual(tr.tlwh[0], 105)
                for _ in range(5):
                    step(obj)
                self.assertFalse(obj.lost_tracklets)
                for i in range(3):
                    tracks = step(obj, (105, .9))
                self.assertNotEqual(tracks[0].track_id, first)

    def test_low_confidence_with_reid(self):
        for cls in (ByteTracker, BotTracker, OCSortTracker, TrackTrackTracker, ImproAssocTracker):
            with self.subTest(cls=cls):
                obj = tracker(cls, reid=True)
                for _ in range(3):
                    tr = step(obj, (100, .9))  # TrackTrack confirms on frame three.
                found = step(obj, (100, .3))
                self.assertEqual(found[0].track_id, tr[0].track_id)
                self.assertAlmostEqual(found[0].score, .3)

    def test_empty_yolox_result_and_nms(self):
        seen = []
        def postprocess(*args):
            seen.append(args)
            return [None]
        stub = SimpleNamespace(postprocess=postprocess)
        with patch.dict(sys.modules, {"yolox.utils": stub}):
            module = runpy.run_path(str(ROOT / "tracker/yolox_utils/postprocess.py"))
            empty = module["postprocess_yolox"](None, 1, .1, None, None, nms_thresh=.95)
        self.assertEqual(seen, [(None, 1, .1, .95)])
        self.assertEqual(tuple(empty.shape), (0, 6))

    def test_expiration_excludes_track_from_next_pool(self):
        obj = tracker(ByteTracker)
        step(obj, (100, .9))
        for _ in range(obj.max_time_lost + 1):
            step(obj)
        self.assertFalse(obj.lost_tracklets)
        self.assertEqual(len(obj.removed_tracklets), 1)
        self.assertFalse(step(obj, (100, .9)))

    def test_buffered_motion_uses_elapsed_frames(self):
        obj = tracker(C_BIoUTracker)
        step(obj, (100, .9))
        self.assertEqual(step(obj, (103, .9))[0].tlwh[0], 103)
        step(obj)
        tr = step(obj, (109, .9))[0]
        tr.predict()
        self.assertEqual(tr.tlwh[0], 112)

    def test_tracktrack_residual_indices(self):
        obj = tracker(TrackTrackTracker)
        for _ in range(3):
            step(obj, (50, .95))
        for _ in range(3):
            found = step(obj, (50, .95), (250, .9))
        np.testing.assert_allclose(sorted(t.tlwh[0] for t in found), [50, 250])

    def test_oc_direction_and_prediction(self):
        velocity = np.array([[0., 1.]])
        previous = np.array([[10, 10, 20, 20, .9]])
        for mode in ("center", "tl", "tr", "bl", "br"):
            score = angle_distance(np.array([[11, 10, 21, 20], [9, 10, 19, 20]]),
                                   previous, velocity, mode)
            self.assertGreater(score[0, 0], score[0, 1])
        for cls in (OCSortTracker, HybridSortTracker):
            obj = tracker(cls)
            step(obj, (100, .9))
            tr = step(obj, (110, .9))[0]
            tr.predict()
            self.assertGreater(tr.tlwh[0], 119)

    def test_appearance_preference_and_refresh(self):
        def det(feature):
            return Tracklet_w_velocity([100, 100, 40, 80], .9, 1, motion="ocsort",
                                       feat=np.asarray(feature, dtype=float))
        tr, same, other = det([1, 0]), det([1, 0]), det([0, 1])
        matches, _, _ = observation_centric_association_w_reid(
            [tr], [other, same], np.zeros((1, 2)), -np.ones((1, 5)))
        np.testing.assert_array_equal(matches, [[0, 1]])
        tr.update(other, 2)
        self.assertGreater(tr.smooth_feat[1], 0)

    def test_ecc_uses_previous_frame_and_full_scale(self):
        gmc = GMC("ecc", downscale=2)
        warp = np.eye(2, 3, dtype=np.float32)
        warp[:, 2] = [3, -1]
        with patch("cv2.findTransformECC", side_effect=lambda *a: (1., warp.copy())) as ecc:
            for value in (0, 10, 20):
                result = gmc.apply(np.full((80, 80, 3), value, np.uint8))
            np.testing.assert_array_equal(ecc.call_args.args[0], 10)
            np.testing.assert_array_equal(result[:, 2], [6, -2])
