import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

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

def plot_cost_history(cost_history: list, best_history: list):
    plt.figure(figsize=(10, 6))
    plt.plot(cost_history, alpha=0.7, label='Cost curent', color='blue')
    plt.plot(best_history, linewidth=2, label='Cel mai bun cost', color='red')
    plt.xlabel('Iterație')
    plt.ylabel('Cost')
    plt.title('Evoluția costului în timpul SA')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("cost_history.png", dpi=150)
    plt.show()

def plot_temperature_schedule(temp_history: list):
    plt.figure(figsize=(10, 6))
    plt.plot(temp_history, color='orange')
    plt.yscale('log')
    plt.xlabel('Iterație')
    plt.ylabel('Temperatură (log)')
    plt.title('Programul de răcire')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("temperature_schedule.png", dpi=150)
    plt.show()

def plot_acceptance_probability(temps: list = [5000, 1000, 200, 50, 10]):
    delta_e_values = np.linspace(0, 1000, 100)
    plt.figure(figsize=(10, 6))
    for T in temps:
        p = np.exp(-delta_e_values / T)
        plt.plot(delta_e_values, p, label=f'T = {T}')
    plt.xlabel('ΔE (deteriorare)')
    plt.ylabel('Probabilitatea de acceptare')
    plt.title('Probabilitatea de acceptare Metropolis')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("acceptance_probability.png", dpi=150)
    plt.show()

def plot_comparison(cities: list, tour_nn: list, tour_sa: list, cost_nn: float, cost_sa: float):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # NN
    coords_nn = [cities[i] for i in tour_nn] + [cities[tour_nn[0]]]
    xs_nn, ys_nn = zip(*coords_nn)
    ax1.plot(xs_nn, ys_nn, 'r-o', markersize=8, linewidth=1.5)
    for idx, (x, y) in enumerate(cities):
        ax1.annotate(str(idx), (x, y), textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax1.set_title(f'Nearest Neighbour\nCost: {cost_nn:.2f}')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.grid(True, alpha=0.3)
    
    # SA
    coords_sa = [cities[i] for i in tour_sa] + [cities[tour_sa[0]]]
    xs_sa, ys_sa = zip(*coords_sa)
    ax2.plot(xs_sa, ys_sa, 'b-o', markersize=8, linewidth=1.5)
    for idx, (x, y) in enumerate(cities):
        ax2.annotate(str(idx), (x, y), textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax2.set_title(f'Simulated Annealing\nCost: {cost_sa:.2f}')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("comparison_nn_sa.png", dpi=150)
    plt.show()

def plot_distance_heatmap(dist_matrix, title="Matricea distanțelor"):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(dist_matrix, annot=len(dist_matrix) <= 15,
                fmt=".0f", cmap="YlOrRd", ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig("distance_heatmap.png", dpi=150)
    plt.show()