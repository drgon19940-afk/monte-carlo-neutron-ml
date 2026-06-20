import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"

import torch
import numpy as np

def test_boundary(model, distance_constraint, L=20.0, n_points=1000, device='cpu', seed=42):
    """
    Evaluate boundary condition on all six faces.
    Returns a dict with max and mean absolute flux on the boundary.
    """
    np.random.seed(seed)
    model.eval()
    model.to(device)

    boundary_points = []
    n_face = n_points // 6
    for face in [0, L]:
        y = np.random.uniform(0, L, n_face)
        z = np.random.uniform(0, L, n_face)
        x = np.full_like(y, face)
        boundary_points.append(np.column_stack([x, y, z]))

    for face in [0, L]:
        x = np.random.uniform(0, L, n_face)
        z = np.random.uniform(0, L, n_face)
        y = np.full_like(x, face)
        boundary_points.append(np.column_stack([x, y, z]))

    for face in [0, L]:
        x = np.random.uniform(0, L, n_face)
        y = np.random.uniform(0, L, n_face)
        z = np.full_like(x, face)
        boundary_points.append(np.column_stack([x, y, z]))

    points = np.vstack(boundary_points)
    x_t = torch.tensor(points[:, 0], dtype=torch.float32, device=device)
    y_t = torch.tensor(points[:, 1], dtype=torch.float32, device=device)
    z_t = torch.tensor(points[:, 2], dtype=torch.float32, device=device)

    with torch.no_grad():
        coords = torch.stack([x_t, y_t, z_t], dim=1)
        raw_flux = model(coords).squeeze()
        phi = distance_constraint.constrained_flux(raw_flux, x_t, y_t, z_t)

    max_abs = torch.max(torch.abs(phi)).item()
    mean_abs = torch.mean(torch.abs(phi)).item()
    raw_max = torch.max(torch.abs(raw_flux)).item()

    print(f"Boundary test:")
    print(f"  Max |φ|       : {max_abs:.6e} (should be near 0)")
    print(f"  Mean |φ|      : {mean_abs:.6e}")
    print(f"  Max |raw_flux|: {raw_max:.6e} (for reference)")

    return {'boundary_max_abs': max_abs, 'boundary_mean_abs': mean_abs}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pinn_models.pinn import PINN
    from pinn_models.distance_constraint import DistanceConstraint

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    model_path = "models_weights/phaseA_model.pt"
    if not os.path.exists(model_path):
        print(f"Model {model_path} not found. Using a dummy model for demo.")
        # Create a dummy model for demonstration
        model = PINN(hidden_dim=128, num_layers=6)
    else:
        model = PINN(hidden_dim=128, num_layers=6)
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    dc = DistanceConstraint(L=20.0)

    test_boundary(model, dc, device=device)