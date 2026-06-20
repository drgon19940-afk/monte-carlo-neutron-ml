# uncertainty_quantification.py – with robust Sequential builder
import os
import sys

print("=== Starting Uncertainty Quantification Script ===")

os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None
    print("tqdm not installed – progress bars disabled.")

from pinn_models.distance_constraint import DistanceConstraint
from physics.laplacian import Laplacian
from physics.constants import compute_keff

# ------------------- Configuration -------------------
L = 20.0
N_MC = 50
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

# Uncertainty method
USE_DROPOUT = False  # Set to True only if models were trained with dropout
NOISE_SCALE = 0.01 * L

# ------------------- Define materials -------------------
materials = [
    ("U235", 0.8, 80.0, 600.0, 2.43),
    ("Pu239", 0.6, 70.0, 700.0, 2.87),
    ("Mix_50-50", 0.7, 75.0, 650.0, 2.65),
]


# ------------------- Build model from state_dict -------------------
def build_model_from_state_dict(state_dict):
    """
    Build a nn.Sequential model that exactly matches the architecture
    of the saved state_dict, mapping parameter keys correctly.
    """
    # Extract all linear layers with their original indices and shapes
    linear_layers = []
    for key in state_dict.keys():
        m = re.match(r'net\.(\d+)\.weight', key)
        if m:
            idx = int(m.group(1))
            shape = state_dict[key].shape
            if len(shape) == 2:  # should always be true for weight
                out_features, in_features = shape
                linear_layers.append((idx, in_features, out_features))
    if not linear_layers:
        raise ValueError("No linear layers found in state_dict")
    linear_layers.sort(key=lambda x: x[0])

    # Build Sequential with Linear + ReLU (except after last)
    layers = []
    for i, (_, in_features, out_features) in enumerate(linear_layers):
        layers.append(nn.Linear(in_features, out_features))
        if i < len(linear_layers) - 1:
            layers.append(nn.ReLU())
    model = nn.Sequential(*layers)

    # Create new state dict with mapped keys
    new_state_dict = {}
    for i, (orig_idx, in_features, out_features) in enumerate(linear_layers):
        # In our Sequential, Linear layers are at even indices: 0, 2, 4, ...
        new_linear_idx = 2 * i
        weight_key = f"net.{orig_idx}.weight"
        bias_key = f"net.{orig_idx}.bias"
        if weight_key in state_dict:
            new_state_dict[f"{new_linear_idx}.weight"] = state_dict[weight_key]
        if bias_key in state_dict:
            new_state_dict[f"{new_linear_idx}.bias"] = state_dict[bias_key]
    # Load the state dict
    model.load_state_dict(new_state_dict, strict=True)
    return model


# ------------------- Helper to load model (with auto-detection) -------------------
def load_model_from_state_dict(model_path, device='cpu'):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    state_dict = torch.load(model_path, map_location=device)
    model = build_model_from_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


# ------------------- Uncertainty functions -------------------
def perturb_inputs(x, y, z, noise_scale=NOISE_SCALE):
    x_pert = x + np.random.normal(0, noise_scale, size=x.shape)
    y_pert = y + np.random.normal(0, noise_scale, size=y.shape)
    z_pert = z + np.random.normal(0, noise_scale, size=z.shape)
    x_pert = np.clip(x_pert, 0, L)
    y_pert = np.clip(y_pert, 0, L)
    z_pert = np.clip(z_pert, 0, L)
    return x_pert, y_pert, z_pert


def mc_forward(model, dc, x, y, z, n_samples=N_MC):
    print(f"    Running {n_samples} forward passes using {'dropout' if USE_DROPOUT else 'input perturbation'}...")
    phi_samples = []
    iterator = range(n_samples)
    if tqdm is not None:
        iterator = tqdm(iterator, desc="  MC passes")

    if USE_DROPOUT:
        model.train()

    for _ in iterator:
        if USE_DROPOUT:
            x_use, y_use, z_use = x, y, z
        else:
            x_use, y_use, z_use = perturb_inputs(x, y, z)

        x_t = torch.tensor(x_use, dtype=torch.float32, device=DEVICE)
        y_t = torch.tensor(y_use, dtype=torch.float32, device=DEVICE)
        z_t = torch.tensor(z_use, dtype=torch.float32, device=DEVICE)
        coords = torch.stack([x_t, y_t, z_t], dim=1)
        with torch.no_grad():
            raw = model(coords).squeeze()
            phi = dc.constrained_flux(raw, x_t, y_t, z_t)
        phi_samples.append(phi.cpu().numpy())

    if USE_DROPOUT:
        model.eval()

    phi_samples = np.array(phi_samples)
    return np.mean(phi_samples, axis=0), np.std(phi_samples, axis=0)


def mc_keff_estimate(model, dc, lap, D, Sigma_a, Sigma_f, nu, n_samples=N_MC, n_mc_points=2000):
    print(f"    Estimating keff with {n_samples} MC samples...")
    keff_vals = []
    np.random.seed(42)
    iterator = range(n_samples)
    if tqdm is not None:
        iterator = tqdm(iterator, desc="  MC keff passes")

    if USE_DROPOUT:
        model.train()

    for _ in iterator:
        x_rand = np.random.uniform(0, L, n_mc_points)
        y_rand = np.random.uniform(0, L, n_mc_points)
        z_rand = np.random.uniform(0, L, n_mc_points)
        if not USE_DROPOUT:
            x_rand, y_rand, z_rand = perturb_inputs(x_rand, y_rand, z_rand)
        x_t = torch.tensor(x_rand, dtype=torch.float32, device=DEVICE, requires_grad=True)
        y_t = torch.tensor(y_rand, dtype=torch.float32, device=DEVICE, requires_grad=True)
        z_t = torch.tensor(z_rand, dtype=torch.float32, device=DEVICE, requires_grad=True)
        coords = torch.stack([x_t, y_t, z_t], dim=1)
        raw = model(coords).squeeze()
        phi = dc.constrained_flux(raw, x_t, y_t, z_t)
        lap_vals = lap.exact_laplacian(model, x_t, y_t, z_t)
        mean_phi = torch.mean(phi)
        mean_lap = torch.mean(lap_vals)
        numerator = nu * Sigma_f * mean_phi
        denominator = -D * mean_lap + Sigma_a * mean_phi
        keff = (numerator / denominator).item()
        keff_vals.append(keff)

    if USE_DROPOUT:
        model.eval()

    return np.mean(keff_vals), np.std(keff_vals)


# ------------------- Main UQ evaluation -------------------
def run_uq():
    print("=== Starting UQ evaluation ===")
    print(f"Uncertainty method: Input Perturbation (noise scale = {NOISE_SCALE:.3f})")

    phases = ['A', 'B', 'C']
    models = {}
    for ph in phases:
        possible_paths = [
            f"models_weights/phase{ph}_model.pt",
            f"training/models_weights/phase{ph}_model.pt"
        ]
        for p in possible_paths:
            if os.path.exists(p):
                print(f"Found model for Phase {ph} at {p}")
                try:
                    models[ph] = load_model_from_state_dict(p, device=DEVICE)
                    break
                except Exception as e:
                    print(f"  Error loading model from {p}: {e}")
        if ph not in models:
            print(f"Phase {ph} model not loaded.")

    if not models:
        print("ERROR: No models loaded. Aborting.")
        return

    dc = DistanceConstraint(L=L)
    lap = Laplacian(dc, chunk_size=32)

    nx, ny = 60, 60
    z_fixed = L / 2
    x = np.linspace(0, L, nx)
    y = np.linspace(0, L, ny)
    X, Y = np.meshgrid(x, y)
    x_flat = X.flatten()
    y_flat = Y.flatten()
    z_flat = np.full_like(x_flat, z_fixed)

    out_dir = "uncertainty_quantification"
    os.makedirs(out_dir, exist_ok=True)

    all_results = []

    for mat_name, D, Sigma_a, Sigma_f, nu in materials:
        print(f"\n{'=' * 60}")
        print(f"Material: {mat_name}")
        keff_analytic = compute_keff(L, D, Sigma_a, Sigma_f, nu, dimensions=3)
        print(f"Analytic keff = {keff_analytic:.6f}")

        for ph, model in models.items():
            print(f"\n--- Phase {ph} ---")
            try:
                mean_phi, std_phi = mc_forward(model, dc, x_flat, y_flat, z_flat, n_samples=N_MC)
                mean_phi_grid = mean_phi.reshape(nx, ny)
                std_phi_grid = std_phi.reshape(nx, ny)

                mean_keff, std_keff = mc_keff_estimate(model, dc, lap, D, Sigma_a, Sigma_f, nu, n_samples=N_MC)

                result = {
                    'material': mat_name,
                    'phase': ph,
                    'keff_analytic': keff_analytic,
                    'keff_mean': mean_keff,
                    'keff_std': std_keff,
                    'mean_flux_std': np.mean(std_phi),
                    'max_flux_std': np.max(std_phi)
                }
                all_results.append(result)
                print(f"  keff = {mean_keff:.6f} ± {std_keff:.6f}")

                fig, ax = plt.subplots(figsize=(6, 5))
                im = ax.contourf(X, Y, std_phi_grid, levels=20, cmap='Reds')
                ax.set_title(f'{mat_name} Phase {ph}\nFlux std (z={z_fixed:.1f})')
                ax.set_xlabel('x')
                ax.set_ylabel('y')
                plt.colorbar(im, ax=ax, label='σ(φ)')
                plt.tight_layout()
                mat_dir = os.path.join(out_dir, mat_name)
                os.makedirs(mat_dir, exist_ok=True)
                plt.savefig(os.path.join(mat_dir, f'phase{ph}_flux_uncertainty.png'), dpi=150)
                plt.close()
                print(f"  Saved flux uncertainty map to {mat_dir}/phase{ph}_flux_uncertainty.png")
            except Exception as e:
                print(f"  Error processing Phase {ph}: {e}")

    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(os.path.join(out_dir, 'uq_summary.csv'), index=False)
        print(f"\nSummary saved to {os.path.join(out_dir, 'uq_summary.csv')}")

        fig, ax = plt.subplots(figsize=(10, 6))
        materials_list = df['material'].unique()
        phases_list = df['phase'].unique()
        x_pos = np.arange(len(materials_list))
        width = 0.25
        for i, ph in enumerate(phases_list):
            subset = df[df['phase'] == ph]
            means = [subset[subset['material'] == mat]['keff_mean'].values[0] for mat in materials_list]
            stds = [subset[subset['material'] == mat]['keff_std'].values[0] for mat in materials_list]
            ax.bar(x_pos + i * width, means, width, yerr=stds, capsize=5, label=f'Phase {ph}')
        ax.set_xticks(x_pos + width)
        ax.set_xticklabels(materials_list)
        ax.set_ylabel('Estimated keff')
        ax.set_title('keff estimates with uncertainty (±1σ)')
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'keff_uncertainty.png'), dpi=150)
        plt.close()
        print(f"Saved keff uncertainty plot to {out_dir}/keff_uncertainty.png")
    else:
        print("No results collected – nothing to save.")

    print("\n=== UQ evaluation complete ===")


if __name__ == "__main__":
    run_uq()