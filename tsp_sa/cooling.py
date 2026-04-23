class CoolingSchedule:
    def __init__(self, initial_temp: float, alpha: float = 0.99):
        self.initial_temp = initial_temp
        self.alpha = alpha

    def get_temp(self, iteration: int) -> float:
        """Răcire geometrică: T = T0 * alpha^iteration"""
        return self.initial_temp * (self.alpha ** iteration)