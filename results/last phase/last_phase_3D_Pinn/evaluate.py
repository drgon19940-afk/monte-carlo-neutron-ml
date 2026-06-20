# evaluate.py – with flexible model path search
import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import pandas as pd
import numpy as np
from pinn_models.pinn import PINN
from pinn_models.distance_constraint import DistanceConstraint
from physics.laplacian import Laplacian
from physics.constants import compute_keff

from validation.test_boundary import test_boundary
from validation.test_flux import test_flux, test_laplacian
from validation.test_keff import test_keff

# ------------------- Configuration -------------------
L = 20.0
D = 1.0
Sigma_a = 99.0
Sigma_f = 583.0
nu = 2.43
keff_true = compute_keff(L, D, Sigma_a, Sigma_f, nu, dimensions=3)
print(f"Analytic keff (ground truth): {keff_true:.6f}")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# ------------------- Helper to load model -------------------
def load_model(model_path, hidden_dim=64, num_layers=4, device='cpu'):
    model = PINN(hidden_dim=hidden_dim, num_layers=num_layers)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# ------------------- Evaluation function -------------------
def evaluate_phase(phase, model, dc, laplacian, x, y, z, phi_true, device):
    print(f"\n{'='*60}")
    print(f"Evaluating Phase {phase}")
    print('='*60)

    metrics = {}

    # 1. Boundary
    metrics.update(test_boundary(model, dc, L=L, n_points=1000, device=device))

    # 2. Flux prediction
    metrics.update(test_flux(model, dc, x, y, z, phi_true, device=device))

    # 3. Laplacian validation
    metrics.update(test_laplacian(model, dc, laplacian, x, y, z, device=device))

    # 4. keff estimation
    metrics.update(test_keff(model, dc, laplacian, x, y, z,
                             D, Sigma_a, Sigma_f, nu, keff_true,
                             n_samples=5000, device=device))

    return metrics

# ------------------- Main -------------------
if __name__ == "__main__":

    # Load validation data (use the same CSV as before)
    data_path = "data/validation_flux.csv"
    if not os.path.exists(data_path):
        print(f"Generating validation data (sine solution) as {data_path} ...")
        os.makedirs("data", exist_ok=True)
        np.random.seed(123)
        n = 5000
        x_val = np.random.uniform(0, L, n)
        y_val = np.random.uniform(0, L, n)
        z_val = np.random.uniform(0, L, n)
        phi_val = np.sin(np.pi*x_val/L)*np.sin(np.pi*y_val/L)*np.sin(np.pi*z_val/L)
        df = pd.DataFrame({'x': x_val, 'y': y_val, 'z': z_val, 'phi_true': phi_val})
        df.to_csv(data_path, index=False)

    df = pd.read_csv(data_path)
    x = torch.tensor(df['x'].values, dtype=torch.float32, device=device, requires_grad=True)
    y = torch.tensor(df['y'].values, dtype=torch.float32, device=device, requires_grad=True)
    z = torch.tensor(df['z'].values, dtype=torch.float32, device=device, requires_grad=True)
    phi_true = torch.tensor(df['phi_true'].values, dtype=torch.float32, device=device)

    # Create constraints and Laplacian (common for all phases)
    dc = DistanceConstraint(L=L)
    laplacian = Laplacian(dc, chunk_size=32)   # same as training

    # Evaluate each phase that exists – try multiple paths
    results = []
    for phase in ['A', 'B', 'C']:
        # Possible model locations
        possible_paths = [
            f"models_weights/phase{phase}_model.pt",
            f"training/models_weights/phase{phase}_model.pt",
            f"./training/models_weights/phase{phase}_model.pt"
        ]
        model_path = None
        for p in possible_paths:
            if os.path.exists(p):
                model_path = p
                break
        if model_path is None:
            print(f"Phase {phase} model not found in any expected location – skipping.")
            continue

        print(f"Loading model from: {model_path}")
        model = load_model(model_path, hidden_dim=64, num_layers=4, device=device)
        metrics = evaluate_phase(phase, model, dc, laplacian, x, y, z, phi_true, device)
        metrics['phase'] = phase
        results.append(metrics)

    # Print summary table
    if results:
        df_results = pd.DataFrame(results)
        cols = ['phase', 'boundary_max_abs', 'boundary_mean_abs',
                'flux_rmse', 'flux_r2', 'lap_mse', 'lap_max_err',
                'keff_estimated', 'keff_true']
        df_results = df_results[cols]
        print("\n" + "="*60)
        print("SUMMARY OF EVALUATION")
        print("="*60)
        print(df_results.to_string(index=False))

        df_results.to_csv("evaluation_summary.csv", index=False)
        print("\nResults saved to evaluation_summary.csv")
    else:
        print("No models found – nothing to evaluate.")