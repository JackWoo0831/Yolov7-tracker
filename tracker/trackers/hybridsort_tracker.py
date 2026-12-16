"""
Hybrid Sort
"""

import numpy as np
from collections import deque
from .basetrack import BaseTrack, TrackState
from .tracklet import Tracklet_w_velocity_four_corner
from .kalman_filters.ocsort_kalman import ObservationReUpdate
from .matching import *

# base class
from .basetracker import BaseTracker

class HybridSortTracker(BaseTracker):
    default_motion = 'hybridsort'
    uses_low_scores = True

    def __init__(self, args, frame_rate=30):
        
        super().__init__(args, frame_rate=frame_rate)

        self.delta_t = 3  # observations backtrack depth

        # once init, clear all trackid count to avoid large id
        BaseTrack.clear_count()

    @staticmethod
    def k_previous_obs(observations, cur_age, k):
        if len(observations) == 0:
            return [-1, -1, -1, -1, -1]
        for i in range(k):
            dt = k - i
            if cur_age - dt in observations:
                return observations[cur_age - dt]
        max_age = max(observations.keys())
        return observations[max_age]

    def update(self, output_results, img, ori_img):
        """
        output_results: processed detections (scale to original size) tlwh format
        """

        self.frame_id += 1
        activated_tracklets = []
        refind_tracklets = []
        lost_tracklets = []
        removed_tracklets = []

        scores = output_results[:, 4]
        bboxes = output_results[:, :4]
        categories = output_results[:, -1]

        remain_inds = scores >= self.args.conf_thresh
        inds_low = scores > self.args.conf_thresh_low
        inds_high = scores < self.args.conf_thresh

        inds_second = np.logical_and(inds_low, inds_high)
        dets_second = bboxes[inds_second]
        dets = bboxes[remain_inds]

        cates = categories[remain_inds]
        cates_second = categories[inds_second]
        
        scores_keep = scores[remain_inds]
        scores_second = scores[inds_second]

        if len(dets) > 0:
            '''Detections'''
            detections = [Tracklet_w_velocity_four_corner(tlwh, s, cate, motion=self.motion, score_thresh=self.args.conf_thresh) for
                          (tlwh, s, cate) in zip(dets, scores_keep, cates)]
        else:
            detections = []

        ''' Add newly detected tracklets to tracked_tracklets'''
        unconfirmed = []
        tracked_tracklets = []  # type: list[Tracklet]
        for track in self.tracked_tracklets:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_tracklets.append(track)

        ''' Step 2: First association, Weak Cues (four corner confidence and score)'''
        tracklet_pool = BaseTracker.joint_tracklets(tracked_tracklets, self.lost_tracklets)

        # Predict the current location with Kalman
        for tracklet in tracklet_pool:
            tracklet.predict()

        velocities = np.array(
            [trk.get_velocity() for trk in tracklet_pool])  # (N, 4, 2)
        
        # last observation, obervation-centric
        # last_boxes = np.array([trk.last_observation for trk in tracklet_pool])

        # historical observations
        k_observations = np.array(
            [self.k_previous_obs(trk.observations, trk.age, self.delta_t) for trk in tracklet_pool])


        # weak cues cost matrix (hmiou + four corner velocity) and assignment
        matches, u_track, u_detection = association_weak_cues(
            tracklets=tracklet_pool, detections=detections, velocities=velocities, 
            previous_obs=k_observations, vdc_weight=0.05)

        for itracked, idet in matches:
            track = tracklet_pool[itracked]
            det = detections[idet]
            if track.state == TrackState.Tracked:
                track.update(detections[idet], self.frame_id)
                activated_tracklets.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_tracklets.append(track)

        ''' Step 3: Second association, with low score detection boxes'''
        # association the untrack to the low score detections
        if len(dets_second) > 0:
            '''Detections'''
            detections_second = [Tracklet_w_velocity_four_corner(tlwh, s, cate, motion=self.motion, score_thresh=self.args.conf_thresh) for
                          (tlwh, s, cate) in zip(dets_second, scores_second, cates_second)]
        else:
            detections_second = []
        r_tracked_tracklets = [tracklet_pool[i] for i in u_track]

        dists = hm_iou_distance(r_tracked_tracklets, detections_second) - score_distance(r_tracked_tracklets, detections_second)

        matches, u_track, u_detection_second = linear_assignment(1.0 - dists, thresh=0.7)
        for itracked, idet in matches:
            track = r_tracked_tracklets[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_tracklets.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_tracklets.append(track)

        
        '''Step 4: Third association, match high-conf remain detections with last observation of tracks'''
        r_tracked_tracklets = [r_tracked_tracklets[i] for i in u_track]  # remain tracklets from last step
        r_detections = [detections[i] for i in u_detection]  # high-conf remain detections

        dists = hm_iou_distance(atracks=[t.last_observation[: 4] for t in r_tracked_tracklets],  # parse bbox directly
                          btracks=[d.tlbr for d in r_detections])

        matches, u_track, u_detection = linear_assignment(1.0 - dists, thresh=0.7)

        for itracked, idet in matches:
            track = r_tracked_tracklets[itracked]
            det = r_detections[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_tracklets.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_tracklets.append(track)

        # for tracks still failed, mark lost
        for it in u_track:
            track = r_tracked_tracklets[it]
            if isinstance(track.kalman_filter, ObservationReUpdate):
                track.kalman_filter.update(None)
            track.prev_score = None
            if not track.state == TrackState.Lost:
                track.mark_lost()
                lost_tracklets.append(track)        


        '''Deal with unconfirmed tracks, usually tracks with only one beginning frame'''
        detections = [r_detections[i] for i in u_detection]
        dists = iou_distance(unconfirmed, detections)
       
        matches, u_unconfirmed, u_detection = linear_assignment(dists, thresh=0.7)

        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_tracklets.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_tracklets.append(track)

        """ Step 4: Init new tracklets"""
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.init_thresh:
                continue
            track.activate(self.frame_id)
            activated_tracklets.append(track)

        """ Step 5: Update state"""
        for track in self.lost_tracklets:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_tracklets.append(track)

        self.tracked_tracklets = [t for t in self.tracked_tracklets if t.state == TrackState.Tracked]
        self.merge_tracklets(activated_tracklets, refind_tracklets, lost_tracklets, removed_tracklets)
        output_tracklets = [track for track in self.tracked_tracklets if track.is_activated]

        return output_tracklets
    