# plot_results.py
import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D

from pinn_models.pinn import PINN
from pinn_models.distance_constraint import DistanceConstraint
from physics.laplacian import Laplacian
from physics.constants import compute_keff

# ------------------- Configuration -------------------
L = 20.0
D = 1.0
Sigma_a = 99.0
Sigma_f = 583.0
nu = 2.43
keff_true = compute_keff(L, D, Sigma_a, Sigma_f, nu, dimensions=3)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# ------------------- Helper to load model -------------------
def load_model(model_path, hidden_dim=64, num_layers=4, device='cpu'):
    model = PINN(hidden_dim=hidden_dim, num_layers=num_layers)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# ------------------- Create evaluation grid on a plane -------------------
def create_2d_grid(L, nx=100, ny=100, z_fixed=10.0):
    x = np.linspace(0, L, nx)
    y = np.linspace(0, L, ny)
    X, Y = np.meshgrid(x, y)
    Z = np.full_like(X, z_fixed)
    # Flatten for model input
    x_flat = X.flatten()
    y_flat = Y.flatten()
    z_flat = Z.flatten()
    return x_flat, y_flat, z_flat, X, Y

def evaluate_on_grid(model, dc, x, y, z):
    x_t = torch.tensor(x, dtype=torch.float32, device=device, requires_grad=True)
    y_t = torch.tensor(y, dtype=torch.float32, device=device, requires_grad=True)
    z_t = torch.tensor(z, dtype=torch.float32, device=device, requires_grad=True)
    with torch.no_grad():
        coords = torch.stack([x_t, y_t, z_t], dim=1)
        raw = model(coords).squeeze()
        phi = dc.constrained_flux(raw, x_t, y_t, z_t)
    return phi.cpu().numpy()

def compute_laplacian_on_grid(model, dc, lap, x, y, z):
    x_t = torch.tensor(x, dtype=torch.float32, device=device, requires_grad=True)
    y_t = torch.tensor(y, dtype=torch.float32, device=device, requires_grad=True)
    z_t = torch.tensor(z, dtype=torch.float32, device=device, requires_grad=True)
    # We need gradients, so no torch.no_grad()
    lap_vals = lap.exact_laplacian(model, x_t, y_t, z_t)
    return lap_vals.cpu().numpy()

# ------------------- Main plotting -------------------
def plot_results():
    # Find models
    phases = ['A', 'B', 'C']
    models = {}
    for ph in phases:
        possible_paths = [
            f"models_weights/phase{ph}_model.pt",
            f"training/models_weights/phase{ph}_model.pt"
        ]
        path = None
        for p in possible_paths:
            if os.path.exists(p):
                path = p
                break
        if path is not None:
            print(f"Loading Phase {ph} from {path}")
            models[ph] = load_model(path, hidden_dim=64, num_layers=4, device=device)
        else:
            print(f"Phase {ph} model not found – skipping.")

    if not models:
        print("No models found. Aborting.")
        return

    dc = DistanceConstraint(L=L)
    lap = Laplacian(dc, chunk_size=32)

    # Create grid
    nx, ny = 80, 80
    z_fixed = L/2
    x_flat, y_flat, z_flat, X, Y = create_2d_grid(L, nx, ny, z_fixed)

    # Analytical solutions
    phi_exact = np.sin(np.pi * x_flat / L) * np.sin(np.pi * y_flat / L) * np.sin(np.pi * z_fixed / L)
    lap_exact = -(3 * np.pi**2 / L**2) * phi_exact

    # Create output directory
    os.makedirs("plots", exist_ok=True)

    # Dictionary to store errors
    errors = {'rmse': {}, 'lap_mse': {}}

    # For each phase, compute predictions and errors
    for ph, model in models.items():
        print(f"Processing Phase {ph}")
        phi_pred = evaluate_on_grid(model, dc, x_flat, y_flat, z_flat)
        lap_pred = compute_laplacian_on_grid(model, dc, lap, x_flat, y_flat, z_flat)

        rmse = np.sqrt(np.mean((phi_pred - phi_exact)**2))
        lap_mse = np.mean((lap_pred - lap_exact)**2)
        errors['rmse'][ph] = rmse
        errors['lap_mse'][ph] = lap_mse

        # Reshape for plotting
        phi_pred_grid = phi_pred.reshape(nx, ny)
        error_grid = (phi_pred - phi_exact).reshape(nx, ny)
        lap_pred_grid = lap_pred.reshape(nx, ny)
        lap_error_grid = (lap_pred - lap_exact).reshape(nx, ny)

        # ---- Plot 1: Predicted flux ----
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        im1 = ax[0].contourf(X, Y, phi_pred_grid, levels=50, cmap='viridis')
        ax[0].set_title(f'Phase {ph}: Predicted φ at z={z_fixed}')
        ax[0].set_xlabel('x')
        ax[0].set_ylabel('y')
        plt.colorbar(im1, ax=ax[0])

        # ---- Plot 2: Error map ----
        im2 = ax[1].contourf(X, Y, error_grid, levels=50, cmap='RdBu_r')
        ax[1].set_title(f'Phase {ph}: |φ_pred - φ_exact|')
        ax[1].set_xlabel('x')
        ax[1].set_ylabel('y')
        plt.colorbar(im2, ax=ax[1])
        plt.tight_layout()
        plt.savefig(f"plots/phase{ph}_flux_slice.png", dpi=150)
        plt.close()

        # ---- Plot 3: Laplacian error ----
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        im3 = ax[0].contourf(X, Y, lap_pred_grid, levels=50, cmap='viridis')
        ax[0].set_title(f'Phase {ph}: Predicted ∇²φ at z={z_fixed}')
        ax[0].set_xlabel('x')
        ax[0].set_ylabel('y')
        plt.colorbar(im3, ax=ax[0])

        im4 = ax[1].contourf(X, Y, lap_error_grid, levels=50, cmap='RdBu_r')
        ax[1].set_title(f'Phase {ph}: |∇²φ_pred - ∇²φ_exact|')
        ax[1].set_xlabel('x')
        ax[1].set_ylabel('y')
        plt.colorbar(im4, ax=ax[1])
        plt.tight_layout()
        plt.savefig(f"plots/phase{ph}_laplacian_slice.png", dpi=150)
        plt.close()

    # ---- Summary bar charts ----
    phases_present = list(models.keys())
    rmse_vals = [errors['rmse'][ph] for ph in phases_present]
    lap_mse_vals = [errors['lap_mse'][ph] for ph in phases_present]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.bar(phases_present, rmse_vals, color=['#1f77b4', '#ff7f0e', '#2ca02c'][:len(phases_present)])
    ax1.set_title('Flux RMSE (central plane)')
    ax1.set_ylabel('RMSE')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    ax2.bar(phases_present, lap_mse_vals, color=['#1f77b4', '#ff7f0e', '#2ca02c'][:len(phases_present)])
    ax2.set_title('Laplacian MSE (central plane)')
    ax2.set_ylabel('MSE')
    ax2.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig("plots/summary_errors.png", dpi=150)
    plt.close()

    # ---- Keff bar chart (if we have evaluation_summary.csv) ----
    if os.path.exists("evaluation_summary.csv"):
        df = pd.read_csv("evaluation_summary.csv")
        if 'phase' in df.columns and 'keff_estimated' in df.columns:
            # Make sure we only plot available phases
            df_plot = df[df['phase'].isin(phases_present)]
            fig, ax = plt.subplots(figsize=(6,4))
            ax.bar(df_plot['phase'], df_plot['keff_estimated'], color='coral')
            ax.axhline(keff_true, color='black', linestyle='--', label=f'True keff = {keff_true:.4f}')
            ax.set_title('Estimated keff')
            ax.set_ylabel('keff')
            ax.legend()
            ax.grid(axis='y', linestyle='--', alpha=0.7)
            plt.tight_layout()
            plt.savefig("plots/keff_comparison.png", dpi=150)
            plt.close()

    print("\nAll plots saved in 'plots/' directory.")
    print("Files created:")
    print(" - plots/phaseX_flux_slice.png")
    print(" - plots/phaseX_laplacian_slice.png")
    print(" - plots/summary_errors.png")
    if os.path.exists("evaluation_summary.csv"):
        print(" - plots/keff_comparison.png")

if __name__ == "__main__":
    plot_results()