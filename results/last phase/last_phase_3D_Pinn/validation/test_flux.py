import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"

import torch
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

def test_flux(model, distance_constraint, x, y, z, phi_true, device='cpu'):
    """
    Compare predicted flux against analytical solution.
    Returns RMSE and R².
    """
    model.eval()
    model.to(device)
    x = x.to(device)
    y = y.to(device)
    z = z.to(device)
    phi_true = phi_true.to(device)

    with torch.no_grad():
        coords = torch.stack([x, y, z], dim=1)
        raw_flux = model(coords).squeeze()
        phi_pred = distance_constraint.constrained_flux(raw_flux, x, y, z)

    phi_pred_np = phi_pred.cpu().numpy()
    phi_true_np = phi_true.cpu().numpy()

    rmse = np.sqrt(mean_squared_error(phi_true_np, phi_pred_np))
    r2 = r2_score(phi_true_np, phi_pred_np)

    print(f"Flux prediction:")
    print(f"  RMSE: {rmse:.6e}")
    print(f"  R²  : {r2:.6f}")

    return {'flux_rmse': rmse, 'flux_r2': r2}


def test_laplacian(model, distance_constraint, laplacian, x, y, z, device='cpu'):
    """
    Compare numerical Laplacian (via the physics module) against analytical Laplacian.
    Returns MSE and max absolute error.
    """
    model.eval()
    model.to(device)
    L = 20.0  # domain size – could be passed or inferred
    x = x.to(device)
    y = y.to(device)
    z = z.to(device)

    phi_analytical = torch.sin(np.pi * x / L) * torch.sin(np.pi * y / L) * torch.sin(np.pi * z / L)
    lap_analytical = - (3 * np.pi ** 2 / L ** 2) * phi_analytical

    lap_numerical = laplacian.exact_laplacian(model, x, y, z)
    error = (lap_numerical - lap_analytical) ** 2
    mse = torch.mean(error).item()
    max_err = torch.max(torch.abs(error)).item()

    print(f"Laplacian validation:")
    print(f"  MSE       : {mse:.6e}")
    print(f"  Max |err| : {max_err:.6e}")

    return {'lap_mse': mse, 'lap_max_err': max_err}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pinn_models.pinn import PINN
    from pinn_models.distance_constraint import DistanceConstraint
    from physics.laplacian import Laplacian
    import pandas as pd

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    model_path = "models_weights/phaseA_model.pt"
    if not os.path.exists(model_path):
        print(f"Model {model_path} not found. Using a dummy model for demo.")
        model = PINN(hidden_dim=128, num_layers=6)
    else:
        model = PINN(hidden_dim=128, num_layers=6)
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    dc = DistanceConstraint(L=20.0)
    lap = Laplacian(dc, chunk_size=256)

    # Load validation data or generate synthetic
    data_path = "data/validation_flux.csv"
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        x = torch.tensor(df['x'].values, dtype=torch.float32)
        y = torch.tensor(df['y'].values, dtype=torch.float32)
        z = torch.tensor(df['z'].values, dtype=torch.float32)
        phi_true = torch.tensor(df['phi_true'].values, dtype=torch.float32)
    else:
        print(f"Data {data_path} not found. Generating synthetic data.")
        L = 20.0
        n = 1000
        x = torch.rand(n) * L
        y = torch.rand(n) * L
        z = torch.rand(n) * L
        phi_true = torch.sin(np.pi * x / L) * torch.sin(np.pi * y / L) * torch.sin(np.pi * z / L)

    test_flux(model, dc, x, y, z, phi_true, device=device)
    test_laplacian(model, dc, lap, x, y, z, device=device)