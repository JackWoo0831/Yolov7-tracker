"""Regression tests for the online BoostTrack++ and ARC-SORT integrations."""
import argparse
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tracker'))

from trackers.boosttrack_tracker import (_associate, _boost_scores, _motion_similarity,
                                         _shape_similarity, _soft_biou)
from trackers.kalman_filters.boosttrack_kalman import BoostTrackKalman
from trackers.registry import TRACKER_DICT, parse_tracker_args


def options(name, *flags):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='mot17')
    with patch.object(sys, 'argv', ['track', '--tracker', name, *flags]):
        args = parse_tracker_args(parser)
    vars(args).update(kalman_format='default', track_buffer=2, device='cpu', trt=False,
                      reid_model='mock', reid_model_path='', reid_crop_size=[128, 64])
    return args


def make_tracker(name, *flags):
    with patch('trackers.classwise_tracker.load_reid_model'):
        return TRACKER_DICT[name](options(name, *flags))


class TrackerOptions(unittest.TestCase):
    def test_defaults_and_overrides(self):
        for name, expected in [('sort', (.2, .3, 'orb')), ('boosttrack++', (.6, .6, 'ecc')),
                               ('arcsort', (.6, .7, 'sparse'))]:
            args = options(name)
            self.assertEqual((args.conf_thresh, args.init_thresh, args.cmc_method), expected)
        self.assertIs(TRACKER_DICT['boosttrack++'], TRACKER_DICT['boosttrackpp'])
        self.assertEqual(options('boosttrackpp', '--dataset', 'mot20').init_thresh, .4)
        self.assertEqual(options('boosttrackpp', '--conf_thresh', '.5').init_thresh, .5)
        self.assertEqual(options('arcsort', '--init_thresh', '.8').init_thresh, .8)


class OnlineChecks:
    def test_class_isolation_expiry_and_empty_frames(self):
        obj = make_tracker(self.name)
        obj.gmc.apply = Mock(return_value=np.eye(2, 3))
        frame = np.zeros((128, 128, 3), np.uint8)
        rows = np.array([[20, 30, 40, 80, .9, c] for c in [4, 2]])
        original = rows.copy()
        out = obj.update(rows, None, frame)
        np.testing.assert_array_equal(rows, original)
        self.assertEqual({t.category: t.track_id for t in out}, {2: 1, 4: 2})
        out = obj.update(rows[:1], None, frame)
        self.assertEqual([t.track_id for t in out], [2])
        self.assertEqual([t.track_id for t in obj.lost_tracklets], [1])
        for _ in range(3):
            self.assertEqual(obj.update([], None, frame), [])
        self.assertFalse(obj.lost_tracklets)
        self.assertEqual({t.track_id for t in obj.removed_tracklets}, {1, 2})
        self.assertEqual(obj.gmc.apply.call_count, 5)
        obj.update(rows[:1], None, frame)
        self.assertEqual(obj.tracked_tracklets[0].track_id, 3)

    def test_reid_crops_and_invalid_boxes(self):
        obj = make_tracker(self.name, '--reid', '--cmc_method', 'none')
        obj.get_feature = Mock(return_value=np.array([[3., 4.]]))
        rows = [[10, 15, 20, 40, .9, 1], [0, 0, 10, -1, .9, 1],
                [np.nan, 0, 10, 20, .9, 1], [100, 0, 10, 20, .9, 1]]
        frame = np.zeros((64, 64, 3), np.uint8)
        for i in range(2):
            out = obj.update(rows, None, frame)
            self.assertEqual([t.track_id for t in out], [1])
            if self.name == 'arcsort' and i == 0:
                # The upstream engine only extracts features if tracks already exist.
                obj.get_feature.assert_not_called()
                continue
            np.testing.assert_allclose(obj.get_feature.call_args[0][0], [[10, 15, 20, 40]])
        self.assertEqual(obj.get_feature.call_count, 1 if self.name == 'arcsort' else 2)


class BoostChecks(OnlineChecks, unittest.TestCase):
    name = 'boosttrackpp'

    def test_filter_state_noise_and_distance(self):
        k = BoostTrackKalman()
        k.initialize([20, 30, 80, .5])
        np.testing.assert_array_equal(k.kf.P.diagonal(), [10] * 4 + [10000] * 4)
        np.testing.assert_array_equal(k.kf.Q.diagonal(), [1] * 4 + [.01] * 4)
        np.testing.assert_array_equal(k.kf.R.diagonal(), [1, 1, 10, .01])
        k.kf.x[4:] = [1, 2, 4, .25]
        k.predict(is_activated=False)
        np.testing.assert_allclose(k.kf.x[:4], [21, 32, 84, .75])
        # The denominator is predicted state variance, excluding sensor noise.
        self.assertAlmostEqual(k.gating_distance(np.array([[21, 32, 94, .75]]))[0], 100 / 10011)

    def test_boost_and_matching(self):
        boxes = np.array([[0., 0, 10, 20], [1., 0, 11, 20], [80., 0, 90, 20]])
        np.testing.assert_allclose(_soft_biou(boxes, boxes, np.ones(3)).diagonal(), 1.)
        np.testing.assert_allclose(_motion_similarity(np.array([[0.], [0.], [14.]])),
                                   [[.5], [.5], [0.]], atol=1e-6)
        sizes = boxes[:1, 2:]
        for corrected, expected in [(False, np.exp(-2)), (True, np.exp(-.5))]:
            self.assertAlmostEqual(_shape_similarity(sizes, [[10., 40.]], corrected)[0, 0], expected)
        # DUO promotes only the local maximum. A stale prediction lowers the DLO threshold.
        scores = _boost_scores(boxes, np.array([.2, .3, .2]), .6, np.array([[20], [20], [1]]),
                               np.array([[0.], [0.], [.85]]), np.array([20]))
        np.testing.assert_allclose(scores, [.2, .6001, .60001])
        inputs = (np.array([[.2]]), np.ones(1), np.ones(1), np.zeros((1, 1)), np.ones((1, 1)))
        self.assertEqual(_associate(*inputs, np.array([[.74]])), ([], [0]))
        self.assertEqual(_associate(*inputs, np.array([[.75]])), ([(0, 0)], []))

    def test_ids_for_unassigned_and_rejected_detections(self):
        obj = make_tracker(self.name, '--cmc_method', 'none')
        obj.update([[10, 10, 40, 80, .9, 1]], None, None)
        # First detection wins the assignment but its IoU is below the final gate.
        out = obj.update([[36, 10, 40, 80, .9, 1], [200, 10, 40, 80, .9, 1]], None, None)
        self.assertEqual({t.track_id: round(t.tlwh[0]) for t in out}, {2: 200, 3: 36})

    def test_low_score_recovery(self):
        obj = make_tracker(self.name, '--cmc_method', 'none')
        for score in [.9] * 8 + [.2]:
            out = obj.update([[10, 10, 40, 80, score, 1]], None, None)
            self.assertEqual([t.track_id for t in out], [1])
            np.testing.assert_allclose(out[0].tlwh, [10, 10, 40, 80], atol=1e-5)
        self.assertGreater(out[0].score, .6)


@unittest.skipUnless(importlib.util.find_spec('arcsort'), 'requires arcsort==0.1.1')
class ARCChecks(OnlineChecks, unittest.TestCase):
    name = 'arcsort'

    def test_online_outputs_match_upstream(self):
        from arcsort import ARCTracker

        for preset, output in [('sportsmot', 'detection'), ('dancetrack', 'kalman')]:
            obj = make_tracker(self.name, '--cmc_method', 'none', '--arcsort_preset', preset,
                               '--arcsort_output_box', output)
            reference = ARCTracker.from_preset(preset, use_cmc=False, output_box=output, track_buffer=2)
            for i, score in enumerate([.9, .8, .9, .9, .4, None, .9, .8, .9, .9]):
                rows = np.empty((0, 6)) if score is None else np.array([[i, 20, 30, 60, score, 0]])
                xyxy = rows.copy()
                xyxy[:, 2:4] += xyxy[:, :2]
                expected = reference.update(xyxy)
                actual = obj.update(rows, None, None)
                self.assertEqual([t.track_id for t in actual], expected[:, 4].tolist())
                for t, row in zip(actual, expected):
                    np.testing.assert_allclose(t.tlbr, row[:4], atol=1e-9)
