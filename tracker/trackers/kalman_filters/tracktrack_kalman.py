import numpy as np

from .botsort_kalman import BotKalman


class TrackTrackKalman(BotKalman):
    """TrackTrack xywh filter, using predicted sizes and confidence-scaled R."""

    def initialize(self, observation):
        self.kf.x = np.r_[observation, np.zeros(4)]
        sizes = np.tile(self.kf.x[2:4], 2)
        self.kf.P = np.diag(np.square(np.r_[2 * sizes, 10 * sizes]))

    def predict(self, is_activated=True):
        sizes = np.tile(self.kf.x[2:4] + self.kf.x[6:8], 2)
        std = np.r_[self._std_weight_position * sizes, self._std_weight_velocity * sizes]
        self.kf.predict(Q=np.diag(np.square(std)))

    def update(self, z, score):
        self.kf.update(z=z, R=(1.0 - score) * self.measurement_noise())
