import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"

import torch
import numpy as np
import pandas as pd

def test_keff(model, distance_constraint, laplacian, x, y, z,
              D, Sigma_a, Sigma_f, nu, keff_true,
              n_samples=5000, device='cpu', seed=42):
    """
    Estimate keff via Monte Carlo integration over the domain.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    model.eval()
    model.to(device)

    L = 20.0
    # Sample random points uniformly in the cube
    x_rand = np.random.uniform(0, L, n_samples)
    y_rand = np.random.uniform(0, L, n_samples)
    z_rand = np.random.uniform(0, L, n_samples)

    # IMPORTANT: set requires_grad=True so that laplacian can compute second derivatives
    x_t = torch.tensor(x_rand, dtype=torch.float32, device=device, requires_grad=True)
    y_t = torch.tensor(y_rand, dtype=torch.float32, device=device, requires_grad=True)
    z_t = torch.tensor(z_rand, dtype=torch.float32, device=device, requires_grad=True)

    with torch.no_grad():
        # Compute flux (no gradients needed for that)
        coords = torch.stack([x_t, y_t, z_t], dim=1)
        raw_flux = model(coords).squeeze()
        phi = distance_constraint.constrained_flux(raw_flux, x_t, y_t, z_t)

    # Compute Laplacian – this requires gradients, so do NOT wrap in no_grad
    lap = laplacian.exact_laplacian(model, x_t, y_t, z_t)

    mean_phi = torch.mean(phi)
    mean_lap = torch.mean(lap)

    numerator = nu * Sigma_f * mean_phi
    denominator = -D * mean_lap + Sigma_a * mean_phi
    keff_estimated = (numerator / denominator).item()

    print(f"keff estimation:")
    print(f"  True keff       : {keff_true:.6f}")
    print(f"  Estimated keff  : {keff_estimated:.6f}")
    print(f"  Relative error  : {abs(keff_estimated - keff_true)/keff_true:.2e}")

    try:
        df = pd.read_csv('analytic_keff_test.csv')
        print("\nAnalytic keff targets (from file):")
        print(df[['material', 'keff']].to_string(index=False))
    except FileNotFoundError:
        pass

    return {'keff_estimated': keff_estimated, 'keff_true': keff_true}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pinn_models.pinn import PINN
    from pinn_models.distance_constraint import DistanceConstraint
    from physics.laplacian import Laplacian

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

    # Nuclear data (adjust to your problem)
    D = 1.0
    Sigma_a = 99.0
    Sigma_f = 583.0
    nu = 2.43
    keff_true = 1.0

    # Dummy tensors – they are not used because test_keff generates random points internally
    x = torch.tensor([0.0], device=device)
    y = torch.tensor([0.0], device=device)
    z = torch.tensor([0.0], device=device)

    test_keff(model, dc, lap, x, y, z,
              D, Sigma_a, Sigma_f, nu, keff_true,
              n_samples=5000, device=device)