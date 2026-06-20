# training/train.py
import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"
# os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"  # keep disabled

import torch
import numpy as np
import argparse
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
import gc

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
keff_analytic = compute_keff(L, D, Sigma_a, Sigma_f, nu, dimensions=3)
print(f"Analytic keff = {keff_analytic:.6f}")

# ------------------- Memory‑safe hyperparameters -------------------
EPOCHS = 1500
LR = 1e-3
HIDDEN_DIM = 64
NUM_LAYERS = 4

# Phase A – safe and fast
BATCH_SIZE_A = 256
CHUNK_SIZE_A = 128
ACCUMULATION_STEPS_A = 1

# Phase B & C – very conservative to avoid memory fault
BATCH_SIZE_BC = 64          # half of previous (128)
CHUNK_SIZE_BC = 32          # half of previous (64)
ACCUMULATION_STEPS_BC = 4   # effective batch = 64 * 4 = 256

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

if device == 'cuda':
    print(f"GPU memory allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    print(f"GPU memory cached:    {torch.cuda.memory_reserved()/1e9:.2f} GB")

# ------------------- Data generation -------------------
def generate_training_data(n_points=20000, L=20.0):
    np.random.seed(42)
    x = np.random.uniform(0, L, n_points)
    y = np.random.uniform(0, L, n_points)
    z = np.random.uniform(0, L, n_points)
    phi_true = np.sin(np.pi * x / L) * np.sin(np.pi * y / L) * np.sin(np.pi * z / L)
    return (torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(z, dtype=torch.float32),
            torch.tensor(phi_true, dtype=torch.float32))

x_data, y_data, z_data, phi_data = generate_training_data(20000)
dataset = TensorDataset(x_data, y_data, z_data, phi_data)

# ------------------- Training function -------------------
def train_phase(phase):
    print(f"\n{'='*60}")
    print(f"Training Phase {phase}")
    print('='*60)

    if phase == 'A':
        batch_size = BATCH_SIZE_A
        chunk_size = CHUNK_SIZE_A
        accum_steps = ACCUMULATION_STEPS_A
    else:
        batch_size = BATCH_SIZE_BC
        chunk_size = CHUNK_SIZE_BC
        accum_steps = ACCUMULATION_STEPS_BC

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = PINN(hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS).to(device)
    dc = DistanceConstraint(L=L)
    lap = Laplacian(dc, chunk_size=chunk_size)

    optimizer = Adam(model.parameters(), lr=LR)

    lambda_data = 1.0
    lambda_pde = 1.0 if phase in ['B', 'C'] else 0.0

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

            if phase == 'B':
                lap_val = lap.hutchinson_laplacian(model, x, y, z)
            elif phase == 'C':
                lap_val = lap.exact_laplacian(model, x, y, z)
            else:
                lap_val = None

            if phase in ['B', 'C']:
                residual = -D * lap_val + Sigma_a * phi - (nu * Sigma_f / keff_analytic) * phi
                pde_loss = torch.mean(residual ** 2)
                total_loss = lambda_data * data_loss + lambda_pde * pde_loss
            else:
                total_loss = data_loss

            loss = total_loss / accum_steps
            loss.backward()

            epoch_loss += total_loss.item()

            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(dataloader):
                optimizer.step()
                optimizer.zero_grad()

            # Explicitly free intermediate tensors
            del x, y, z, coords, raw, phi, data_loss
            if phase in ['B', 'C']:
                del lap_val, residual, pde_loss
            torch.cuda.empty_cache()

        # Free memory after each epoch
        torch.cuda.empty_cache()
        gc.collect()

        if epoch % 500 == 0:
            avg_loss = epoch_loss / len(dataloader)
            print(f"Phase {phase}, Epoch {epoch:5d}, Loss: {avg_loss:.6f}")

    os.makedirs("models_weights", exist_ok=True)
    torch.save(model.state_dict(), f"models_weights/phase{phase}_model.pt")
    print(f"Phase {phase} model saved to models_weights/phase{phase}_model.pt")

# ------------------- Main -------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=str, choices=['A','B','C'], default=None,
                        help="Phase to train (A, B, or C). If not given, trains all phases.")
    args = parser.parse_args()

    if args.phase is None:
        for ph in ['A', 'B', 'C']:
            train_phase(ph)
    else:
        train_phase(args.phase)
