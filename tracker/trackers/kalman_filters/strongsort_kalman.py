from .bytetrack_kalman import ByteKalman


class NSAKalman(ByteKalman):
    """StrongSORT scales the xyah measurement standard deviations by 1-score."""

    def predict(self, is_activated=True):
        # DeepSORT and StrongSORT retain height velocity while lost.
        super().predict(is_activated=True)

    def measurement_noise(self, score=0.0):
        return (1.0 - score) ** 2 * super().measurement_noise()

    def update(self, z, score):
        self.kf.update(z=z, R=self.measurement_noise(score))
