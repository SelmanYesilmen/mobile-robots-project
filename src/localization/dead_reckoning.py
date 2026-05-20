"""Dead Reckoning — encoder entegrasyonu, hata düzeltmesi yok."""
from src.core.robot import Robot, RobotState
from src.config import DT


class DeadReckoning:
    """Sadece encoder ile pozisyon takibi. Hata düzeltmesi YOK."""

    def __init__(self, initial_state: RobotState):
        self.state = initial_state

    def update(self, v_enc: float, omega_enc: float) -> RobotState:
        """Encoder ölçümlerini integrate et.

        Args:
            v_enc:     Encoder'dan okunan doğrusal hız [m/s]
            omega_enc: Encoder'dan okunan açısal hız [rad/s]

        Returns:
            Güncellenmiş tahmini durum.
        """
        self.state = Robot.predict(self.state, v_enc, omega_enc, DT)
        return self.state
