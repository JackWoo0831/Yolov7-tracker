"""BoostTrack++ constant-noise model in [cx, cy, h, w/h] coordinates."""
import numpy as np

from .base_kalman import BaseKalman


class BoostTrackKalman(BaseKalman):
    def __init__(self):
        transition = np.eye(8)
        transition[:4, 4:] = np.eye(4)
        super().__init__(
            F=transition, H=np.eye(4, 8),
            P=np.diag([10.] * 4 + [10000.] * 4),
            Q=np.diag([1.] * 4 + [.01] * 4),
            R=np.diag([1., 1., 10., .01]),
        )

    def initialize(self, observation):
        self.kf.x = np.r_[observation, np.zeros(4)]

    def predict(self, is_activated=True):
        # Height and ratio both have a velocity, including during occlusion.
        self.kf.predict()

    def gating_distance(self, measurements, only_position=False):
        # BoostTrack's similarity uses diagonal P, not DeepSORT innovation S.
        n = 2 if only_position else 4
        delta = measurements[:, :n] - self.kf.x[:n]
        return (delta ** 2 / self.kf.P.diagonal()[:n]).sum(axis=1)
