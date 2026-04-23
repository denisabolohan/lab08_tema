import time
import matplotlib.pyplot as plt
from tsp_simanneal import generate_cities, build_distance_matrix, nearest_neighbour_tour, TSPSolver
from tsp_sa.tsp_utils import tour_cost
from tsp_sa.annealer import SimulatedAnnealingTSP

sizes = [8, 12, 20, 25]
times_lib, times_own = [], []
costs_lib, costs_own = [], []

for n in sizes:
    cities = generate_cities(n, seed=42 + n)  # different seed for variety
    dist = build_distance_matrix(cities)
    
    # --- simanneal ---
    t0 = time.time()
    solver = TSPSolver(nearest_neighbour_tour(dist)[:], dist)
    solver.Tmax, solver.Tmin, solver.steps = 10000, 1, 50000
    _, cost = solver.anneal()
    times_lib.append(time.time() - t0)
    costs_lib.append(cost)
    
    # --- implementare proprie ---
    t0 = time.time()
    sa = SimulatedAnnealingTSP(dist, nearest_neighbour_tour(dist), T_max=10000, T_min=1, alpha=0.995, max_iterations=50000)
    _, cost = sa.solve()
    times_own.append(time.time() - t0)
    costs_own.append(cost)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
x = range(len(sizes))
width = 0.35
ax1.bar([i - width/2 for i in x], times_lib, width, label="simanneal", color="steelblue")
ax1.bar([i + width/2 for i in x], times_own, width, label="Python pur", color="seagreen")
ax1.set_xticks(list(x))
ax1.set_xticklabels([str(n) for n in sizes])
ax1.set_xlabel("N (număr de orașe)")
ax1.set_ylabel("Timp (s)")
ax1.set_title("Timp de execuție vs. N")
ax1.legend()
ax1.grid(axis="y", alpha=0.3)

ax2.plot(sizes, costs_lib, 'o-', color="steelblue", label="simanneal")
ax2.plot(sizes, costs_own, 's--', color="seagreen", label="Python pur")
ax2.set_xlabel("N (număr de orașe)")
ax2.set_ylabel("Cost tur")
ax2.set_title("Calitatea soluției vs. N")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle("Comparație simanneal vs. implementare proprie", fontweight="bold")
plt.tight_layout()
plt.savefig("benchmark_comparison.png", dpi=150)
plt.show()