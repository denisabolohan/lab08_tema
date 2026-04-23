from tsp_sa.tsp_utils import generate_cities, build_distance_matrix, tour_cost, nearest_neighbour_tour
from tsp_sa.annealer import SimulatedAnnealingTSP
from tsp_sa.visualization import (plot_tour, plot_cost_history, plot_temperature_schedule,
                                  plot_acceptance_probability, plot_comparison, plot_distance_heatmap)

if __name__ == "__main__":
    N = 20  # număr de orașe
    cities = generate_cities(N)
    dist = build_distance_matrix(cities)
    
    # Stare inițială: Nearest Neighbour
    init_tour = nearest_neighbour_tour(dist)
    init_cost = tour_cost(init_tour, dist)
    print(f"Cost tur inițial (NN): {init_cost:.2f}")
    
    # Configurare SA
    sa = SimulatedAnnealingTSP(dist, init_tour, T_max=10000.0, T_min=1.0, alpha=0.995, max_iterations=50000)
    
    # Rulare SA
    best_tour, best_cost = sa.solve()
    print(f"Cost tur optim (SA): {best_cost:.2f}")
    print(f"Tur: {best_tour}")
    
    # Vizualizări
    plot_tour(cities, init_tour, "Tur Initial NN")
    plot_tour(cities, best_tour, "Tur Optim SA")
    plot_cost_history(sa.cost_history, sa.best_history)
    plot_temperature_schedule(sa.temp_history)
    plot_acceptance_probability()
    plot_comparison(cities, init_tour, best_tour, init_cost, best_cost)
    plot_distance_heatmap(dist)