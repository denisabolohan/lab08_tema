import random
import math
from .tsp_utils import tour_cost
from .cooling import CoolingSchedule

class SimulatedAnnealingTSP:
    def __init__(self, distance_matrix: list[list[float]], initial_tour: list[int],
                 T_max: float = 10000.0, T_min: float = 1.0, alpha: float = 0.995,
                 max_iterations: int = 50000):
        self.distance_matrix = distance_matrix
        self.current_tour = initial_tour[:]
        self.best_tour = initial_tour[:]
        self.best_cost = tour_cost(self.best_tour, self.distance_matrix)
        self.T_max = T_max
        self.T_min = T_min
        self.alpha = alpha
        self.max_iterations = max_iterations
        self.cooling = CoolingSchedule(T_max, alpha)
        self.cost_history = []
        self.best_history = []
        self.temp_history = []

    def _generate_neighbor(self, tour: list[int]) -> list[int]:
        """Operator de vecinătate: 2-opt swap."""
        n = len(tour)
        i, j = sorted(random.sample(range(n), 2))
        new_tour = tour[:i] + tour[i:j+1][::-1] + tour[j+1:]
        return new_tour

    def _acceptance_probability(self, delta_e: float, temp: float) -> float:
        if delta_e <= 0:
            return 1.0
        return math.exp(-delta_e / temp)

    def solve(self) -> tuple[list[int], float]:
        T = self.T_max
        iteration = 0
        while iteration < self.max_iterations and T > self.T_min:
            new_tour = self._generate_neighbor(self.current_tour)
            current_cost = tour_cost(self.current_tour, self.distance_matrix)
            new_cost = tour_cost(new_tour, self.distance_matrix)
            delta_e = new_cost - current_cost

            if random.random() < self._acceptance_probability(delta_e, T):
                self.current_tour = new_tour
                if new_cost < self.best_cost:
                    self.best_tour = new_tour[:]
                    self.best_cost = new_cost

            self.cost_history.append(current_cost)
            self.best_history.append(self.best_cost)
            self.temp_history.append(T)

            T = self.cooling.get_temp(iteration)
            iteration += 1

        return self.best_tour, self.best_cost