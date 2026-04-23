"""
TSP rezolvat cu biblioteca simanneal
Referință: https://github.com/perrygeo/simanneal
"""
import math
import random
from simanneal import Annealer
import matplotlib.pyplot as plt
import numpy as np

# ─── Generare date ────────────────────────────────────────────────────────────
def generate_cities(n: int, seed: int = 42) -> list[tuple[float, float]]:
    """Generează n orașe cu coordonate aleatoare în [0, 100]."""
    random.seed(seed)
    return [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(n)]

def euclidean_distance(c1: tuple, c2: tuple) -> float:
    return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)

def build_distance_matrix(cities: list) -> list[list[float]]:
    n = len(cities)
    return [[euclidean_distance(cities[i], cities[j]) for j in range(n)]
            for i in range(n)]

def tour_cost(tour: list, dist: list[list[float]]) -> float:
    return sum(dist[tour[i]][tour[(i + 1) % len(tour)]] for i in range(len(tour)))

# ─── Stare inițială: Nearest Neighbour ────────────────────────────────────────
def nearest_neighbour_tour(dist: list[list[float]], start: int = 0) -> list[int]:
    n = len(dist)
    visited = [False] * n
    tour = [start]
    visited[start] = True
    for _ in range(n - 1):
        last = tour[-1]
        nearest = min((dist[last][j], j) for j in range(n) if not visited[j])[1]
        tour.append(nearest)
        visited[nearest] = True
    return tour

# ─── Clasa Annealer pentru TSP ────────────────────────────────────────────────
class TSPSolver(Annealer):
    """
    Subclasă a Annealer din simanneal.
    Starea (self.state) este un tur - o listă de indici ai orașelor.
    """
    def __init__(self, state: list[int], distance_matrix: list[list[float]]):
        self.distance_matrix = distance_matrix
        super().__init__(state)

    def move(self):
        """Operator de vecinătate: 2-opt swap."""
        n = len(self.state)
        i, j = sorted(random.sample(range(n), 2))
        self.state[i:j + 1] = self.state[i:j + 1][::-1]

    def energy(self) -> float:
        """Funcția de cost - lungimea totală a turului."""
        return tour_cost(self.state, self.distance_matrix)

# ─── Vizualizare tur ──────────────────────────────────────────────────────────
def plot_tour(cities: list, tour: list[int], title: str = "TSP Tour"):
    coords = [cities[i] for i in tour] + [cities[tour[0]]]
    xs, ys = zip(*coords)
    plt.figure(figsize=(8, 6))
    plt.plot(xs, ys, 'b-o', markersize=8, linewidth=1.5)
    for idx, (x, y) in enumerate(cities):
        plt.annotate(str(idx), (x, y), textcoords="offset points",
                     xytext=(5, 5), fontsize=9)
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{title.replace(' ', '_')}.png", dpi=150)
    plt.show()

# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    N = 20                       # număr de orașe
    cities = generate_cities(N)
    dist = build_distance_matrix(cities)
    
    # Stare inițială: Nearest Neighbour
    init_tour = nearest_neighbour_tour(dist)
    print(f"Cost tur inițial (NN):  {tour_cost(init_tour, dist):.2f}")
    
    # Configurare SA
    solver = TSPSolver(init_tour[:], dist)   # copie a stării inițiale
    solver.Tmax = 10000.0    # temperatura maximă
    solver.Tmin = 1.0        # temperatura minimă
    solver.steps = 50000     # număr total de pași
    solver.updates = 100     # numărul de actualizări afișate în consolă
    
    # Rulare SA
    best_tour, best_cost = solver.anneal()
    print(f"Cost tur optim (SA):    {best_cost:.2f}")
    print(f"Tur: {best_tour}")
    
    # Vizualizare
    plot_tour(cities, init_tour, "Tur Initial NN")
    plot_tour(cities, best_tour, "Tur Optim SA simanneal")