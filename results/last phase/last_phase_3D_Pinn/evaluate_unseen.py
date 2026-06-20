# evaluate_unseen.py
import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from pinn_models.pinn import PINN
from pinn_models.distance_constraint import DistanceConstraint
from physics.laplacian import Laplacian
from physics.constants import compute_keff

# ------------------- Configuration -------------------
L = 20.0
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# ------------------- Define unseen materials -------------------
# Each material: (name, D, Sigma_a, Sigma_f, nu)
materials = [
    ("U235", 0.8, 80.0, 600.0, 2.43),
    ("Pu239", 0.6, 70.0, 700.0, 2.87),
    ("Mix_50-50", 0.7, 75.0, 650.0, 2.65),
    # Add more as needed
]

# ------------------- Helper to load model -------------------
def load_model(model_path, hidden_dim=64, num_layers=4, device='cpu'):
    model = PINN(hidden_dim=hidden_dim, num_layers=num_layers)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# ------------------- Functions to evaluate on grid -------------------
def create_grid(L, nx=50, ny=50, nz=50):
    x = np.linspace(0, L, nx)
    y = np.linspace(0, L, ny)
    z = np.linspace(0, L, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    x_flat = X.flatten()
    y_flat = Y.flatten()
    z_flat = Z.flatten()
    return x_flat, y_flat, z_flat, X, Y, Z

def evaluate_on_grid(model, dc, x, y, z):
    x_t = torch.tensor(x, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    z_t = torch.tensor(z, dtype=torch.float32, device=device)
    with torch.no_grad():
        coords = torch.stack([x_t, y_t, z_t], dim=1)
        raw = model(coords).squeeze()
        phi = dc.constrained_flux(raw, x_t, y_t, z_t)
    return phi.cpu().numpy()

def compute_laplacian_on_grid(model, dc, lap, x, y, z):
    x_t = torch.tensor(x, dtype=torch.float32, device=device, requires_grad=True)
    y_t = torch.tensor(y, dtype=torch.float32, device=device, requires_grad=True)
    z_t = torch.tensor(z, dtype=torch.float32, device=device, requires_grad=True)
    lap_vals = lap.exact_laplacian(model, x_t, y_t, z_t)
    return lap_vals.cpu().numpy()

def estimate_keff_from_flux(model, dc, lap, D, Sigma_a, Sigma_f, nu, n_samples=5000):
    np.random.seed(42)
    x_rand = np.random.uniform(0, L, n_samples)
    y_rand = np.random.uniform(0, L, n_samples)
    z_rand = np.random.uniform(0, L, n_samples)
    x_t = torch.tensor(x_rand, dtype=torch.float32, device=device, requires_grad=True)
    y_t = torch.tensor(y_rand, dtype=torch.float32, device=device, requires_grad=True)
    z_t = torch.tensor(z_rand, dtype=torch.float32, device=device, requires_grad=True)
    with torch.no_grad():
        coords = torch.stack([x_t, y_t, z_t], dim=1)
        raw = model(coords).squeeze()
        phi = dc.constrained_flux(raw, x_t, y_t, z_t)
    lap_vals = lap.exact_laplacian(model, x_t, y_t, z_t)
    mean_phi = torch.mean(phi)
    mean_lap = torch.mean(lap_vals)
    numerator = nu * Sigma_f * mean_phi
    denominator = -D * mean_lap + Sigma_a * mean_phi
    keff = (numerator / denominator).item()
    return keff

# ------------------- Main evaluation -------------------
def evaluate_unseen():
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

    # Create output folder
    out_dir = "evaluation_unseen"
    os.makedirs(out_dir, exist_ok=True)

    dc = DistanceConstraint(L=L)
    lap = Laplacian(dc, chunk_size=32)

    # Create a grid for residual visualisation (2D slice at z=L/2)
    nx, ny = 60, 60
    z_fixed = L/2
    x_flat, y_flat, z_flat, X, Y, Z = create_grid(L, nx, ny, 1)
    # z_flat is constant, so we can use it

    # Dictionary to store results
    all_results = []

    for mat_name, D, Sigma_a, Sigma_f, nu in materials:
        print(f"\n{'='*60}")
        print(f"Evaluating material: {mat_name}")
        print(f"D={D}, Sigma_a={Sigma_a}, Sigma_f={Sigma_f}, nu={nu}")
        print('='*60)

        # Analytic keff for this material
        keff_analytic = compute_keff(L, D, Sigma_a, Sigma_f, nu, dimensions=3)
        print(f"Analytic keff = {keff_analytic:.6f}")

        # For each phase, compute metrics on the slice (and also keff estimate)
        for ph, model in models.items():
            print(f"\n--- Phase {ph} ---")
            # Get predictions on the slice
            phi_pred = evaluate_on_grid(model, dc, x_flat, y_flat, z_flat)
            lap_pred = compute_laplacian_on_grid(model, dc, lap, x_flat, y_flat, z_flat)

            # Compute PDE residual using this material's cross-sections and analytic keff
            # Residual = -D ∇²φ + Σ_a φ - (νΣ_f/keff_analytic) φ
            residual = -D * lap_pred + Sigma_a * phi_pred - (nu * Sigma_f / keff_analytic) * phi_pred
            residual_abs = np.abs(residual)
            mean_residual = np.mean(residual_abs)
            max_residual = np.max(residual_abs)

            # Estimate keff from the flux (using Monte Carlo)
            keff_est = estimate_keff_from_flux(model, dc, lap, D, Sigma_a, Sigma_f, nu)

            # Store metrics
            result = {
                'material': mat_name,
                'phase': ph,
                'D': D,
                'Sigma_a': Sigma_a,
                'Sigma_f': Sigma_f,
                'nu': nu,
                'keff_analytic': keff_analytic,
                'keff_estimated': keff_est,
                'mean_residual_abs': mean_residual,
                'max_residual_abs': max_residual,
                'keff_error': abs(keff_est - keff_analytic)
            }
            all_results.append(result)

            # Save residual map for this material and phase
            residual_grid = residual.reshape(nx, ny)
            fig, ax = plt.subplots(figsize=(6,5))
            im = ax.contourf(X[:,:,0], Y[:,:,0], residual_grid, levels=50, cmap='RdBu_r')
            ax.set_title(f'PDE Residual: {mat_name}, Phase {ph}\n(z={z_fixed:.1f})')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            plt.colorbar(im, ax=ax, label='Residual')
            plt.tight_layout()
            # Create subfolder per material
            mat_dir = os.path.join(out_dir, mat_name)
            os.makedirs(mat_dir, exist_ok=True)
            plt.savefig(os.path.join(mat_dir, f'phase{ph}_residual_slice.png'), dpi=150)
            plt.close()

        # Also save a comparison of residuals for all phases for this material
        # We already have all_results, so we'll plot later

    # Convert results to DataFrame and save summary
    df_results = pd.DataFrame(all_results)
    # Reorder columns
    cols = ['material', 'phase', 'D', 'Sigma_a', 'Sigma_f', 'nu',
            'keff_analytic', 'keff_estimated', 'keff_error',
            'mean_residual_abs', 'max_residual_abs']
    df_results = df_results[cols]
    df_results.to_csv(os.path.join(out_dir, 'summary.csv'), index=False)
    print(f"\nSummary saved to {os.path.join(out_dir, 'summary.csv')}")

    # Generate summary plots
    # 1. Bar chart of keff error per material and phase
    fig, ax = plt.subplots(figsize=(8,5))
    materials_list = df_results['material'].unique()
    phases_list = df_results['phase'].unique()
    x_pos = np.arange(len(materials_list))
    width = 0.25
    for i, ph in enumerate(phases_list):
        subset = df_results[df_results['phase']==ph]
        errs = [subset[subset['material']==mat]['keff_error'].values[0] for mat in materials_list]
        ax.bar(x_pos + i*width, errs, width, label=f'Phase {ph}')
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels(materials_list)
    ax.set_ylabel('|keff_est - keff_analytic|')
    ax.set_title('Keff estimation error for unseen materials')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'keff_errors.png'), dpi=150)
    plt.close()

    # 2. Bar chart of mean residual per phase per material
    fig, ax = plt.subplots(figsize=(8,5))
    for i, ph in enumerate(phases_list):
        subset = df_results[df_results['phase']==ph]
        means = [subset[subset['material']==mat]['mean_residual_abs'].values[0] for mat in materials_list]
        ax.bar(x_pos + i*width, means, width, label=f'Phase {ph}')
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels(materials_list)
    ax.set_ylabel('Mean absolute residual')
    ax.set_title('PDE residual magnitude for unseen materials')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'residuals.png'), dpi=150)
    plt.close()

    print(f"All plots saved in '{out_dir}/'")

if __name__ == "__main__":
    evaluate_unseen()