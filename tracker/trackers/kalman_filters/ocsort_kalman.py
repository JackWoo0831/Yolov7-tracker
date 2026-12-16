import numpy as np

from .sort_kalman import SORTKalman


class ObservationReUpdate:
    """Observation-centric re-update, with a checkpoint at the first missing frame."""

    def initialize(self, observation):
        super().initialize(observation)
        self.last_z = np.asarray(observation, dtype=float).copy()
        self.missing = 0
        self.checkpoint = None

    @staticmethod
    def _xywh(z):
        x, y, area, ratio = z[0], z[1], z[2], z[-1]
        return np.array([x, y, np.sqrt(area * ratio), np.sqrt(area / ratio)])

    def update(self, z):
        if z is None:
            if not self.missing:
                self.checkpoint = self.kf.x.copy(), self.kf.P.copy()
            self.missing += 1
            return

        z = np.asarray(z, dtype=float).reshape(-1)
        if self.missing:
            self.kf.x, self.kf.P = self.checkpoint
            start = self._xywh(self.last_z)
            step = (self._xywh(z) - start) / (self.missing + 1)
            # Replay only missing frames. Consume the real endpoint once below.
            for i in range(1, self.missing + 1):
                x, y, w, h = start + i * step
                virtual = self.last_z + (z - self.last_z) * (i / (self.missing + 1))
                virtual[0:3] = x, y, w * h
                virtual[-1] = w / h
                self.kf.update(virtual)
                self.predict()
            self.checkpoint = None
            self.missing = 0

        self.kf.update(z)
        self.last_z = z.copy()


class OCSORTKalman(ObservationReUpdate, SORTKalman):
    pass
