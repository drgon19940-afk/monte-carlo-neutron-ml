# train_C.py – safe version (identical to Phase B settings)
import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"

import torch
import numpy as np
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pinn_models.pinn import PINN
from pinn_models.distance_constraint import DistanceConstraint
from physics.laplacian import Laplacian
from physics.constants import compute_keff

# ---------- Config ----------
L = 20.0
D = 1.0
Sigma_a = 99.0
Sigma_f = 583.0
nu = 2.43
keff_analytic = compute_keff(L, D, Sigma_a, Sigma_f, nu, dimensions=3)
print(f"Analytic keff = {keff_analytic:.6f}")

EPOCHS = 1000               # convergence achieved by then
BATCH_SIZE = 124             # safe for exact Laplacian
CHUNK_SIZE = 32             # safe for exact Laplacian
ACCUM_STEPS = 4             # effective batch = 256
LR = 1e-3
HIDDEN_DIM = 64
NUM_LAYERS = 4

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# ---------- Data ----------
np.random.seed(42)
n = 20000
x = np.random.uniform(0, L, n)
y = np.random.uniform(0, L, n)
z = np.random.uniform(0, L, n)
phi_true = np.sin(np.pi*x/L)*np.sin(np.pi*y/L)*np.sin(np.pi*z/L)

x_t = torch.tensor(x, dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.float32)
z_t = torch.tensor(z, dtype=torch.float32)
phi_t = torch.tensor(phi_true, dtype=torch.float32)

dataset = TensorDataset(x_t, y_t, z_t, phi_t)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ---------- Model ----------
model = PINN(hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS).to(device)
dc = DistanceConstraint(L=L)
lap = Laplacian(dc, chunk_size=CHUNK_SIZE)
optimizer = Adam(model.parameters(), lr=LR)

lambda_data = 1.0
lambda_pde = 1.0

# ---------- Train ----------
print("\n" + "="*60)
print("Training Phase C (exact Laplacian)")
print("="*60)

for epoch in range(EPOCHS):
    epoch_loss = 0.0
    optimizer.zero_grad()
    for batch_idx, batch in enumerate(dataloader):
        x, y, z, phi_target = [t.to(device) for t in batch]
        x.requires_grad_(True)
        y.requires_grad_(True)
        z.requires_grad_(True)

        coords = torch.stack([x, y, z], dim=1)
        raw = model(coords).squeeze()
        phi = dc.constrained_flux(raw, x, y, z)

        data_loss = torch.mean((phi - phi_target) ** 2)

        # exact Laplacian
        lap_val = lap.exact_laplacian(model, x, y, z)
        residual = -D * lap_val + Sigma_a * phi - (nu * Sigma_f / keff_analytic) * phi
        pde_loss = torch.mean(residual ** 2)

        total_loss = lambda_data * data_loss + lambda_pde * pde_loss

        loss = total_loss / ACCUM_STEPS
        loss.backward()
        epoch_loss += total_loss.item()

        if (batch_idx + 1) % ACCUM_STEPS == 0 or (batch_idx + 1) == len(dataloader):
            optimizer.step()
            optimizer.zero_grad()

        # free memory
        del x, y, z, coords, raw, phi, data_loss, lap_val, residual, pde_loss
        torch.cuda.empty_cache()

    if epoch % 500 == 0:
        print(f"Phase C, Epoch {epoch:5d}, Loss: {epoch_loss/len(dataloader):.6f}")

os.makedirs("models_weights", exist_ok=True)
torch.save(model.state_dict(), "models_weights/phaseC_model.pt")
print("Phase C model saved to models_weights/phaseC_model.pt")