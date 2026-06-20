import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class PhaseBTrainer:
    def __init__(self, model, distance_constraint, learning_rate=1e-3, lambda_pde=0.1):
        self.model = model
        self.dc = distance_constraint
        self.laplacian = None
        self.residual = None
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=20)
        self.lambda_pde = lambda_pde
        self.keff = nn.Parameter(torch.tensor(1.0, requires_grad=True))

    def setup_physics(self, laplacian, residual):
        self.laplacian = laplacian
        self.residual = residual

    def train(self, x, y, z, phi_true, D, Sigma_a, Sigma_f, nu, epochs=200):
        for epoch in range(epochs):
            self.model.train()
            self.optimizer.zero_grad()

            coords = torch.stack([x, y, z], dim=1)
            raw_flux = self.model(coords).squeeze()
            phi_pred = self.dc.constrained_flux(raw_flux, x, y, z)

            loss_data = nn.MSELoss()(phi_pred, phi_true)
            loss_norm = (torch.mean(phi_pred) - 1.0) ** 2

            loss_pde = self.residual.loss_pde(
                self.model, x, y, z, D, Sigma_a, Sigma_f, nu, self.keff
            )

            loss = loss_data + 0.1 * loss_norm + self.lambda_pde * loss_pde

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Loss = {loss.item():.6f}, "
                      f"PDE = {loss_pde.item():.6f}, "
                      f"keff = {self.keff.item():.4f}")

            self.scheduler.step(loss)

        return self.model, self.keff


if __name__ == "__main__":
    # ------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

    DATA_PATH = os.path.join(PROJECT_ROOT, "data", "validation_flux.csv")
    MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models_weights", "phaseB_model.pt")

    EPOCHS = 200
    LEARNING_RATE = 1e-3
    LAMBDA_PDE = 0.1
    HIDDEN_DIM = 128
    NUM_LAYERS = 6

    # Material properties (fuel region)
    D = 1.0
    Sigma_a = 99.0
    Sigma_f = 583.0
    nu = 2.43

    # ------------------------------------------------------------
    # Imports
    # ------------------------------------------------------------
    from pinn_models.pinn import PINN
    from pinn_models.distance_constraint import DistanceConstraint
    from physics.laplacian import Laplacian
    from physics.residuals import PDE_Residual

    # ------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Could not find {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    x = torch.tensor(df['x'].values, dtype=torch.float32)
    y = torch.tensor(df['y'].values, dtype=torch.float32)
    z = torch.tensor(df['z'].values, dtype=torch.float32)
    phi_true = torch.tensor(df['phi_true'].values, dtype=torch.float32)

    # ------------------------------------------------------------
    # Create model, constraint, and physics
    # ------------------------------------------------------------
    model = PINN(hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
    # Optionally load Phase A model:
    # model.load_state_dict(torch.load(os.path.join(PROJECT_ROOT, "models_weights", "phaseA_model.pt")))

    dc = DistanceConstraint(L=20.0)
    laplacian = Laplacian(dc, chunk_size=256)
    residual = PDE_Residual(laplacian, dc)

    trainer = PhaseBTrainer(model, dc, learning_rate=LEARNING_RATE, lambda_pde=LAMBDA_PDE)
    trainer.setup_physics(laplacian, residual)

    # ------------------------------------------------------------
    # Train
    # ------------------------------------------------------------
    print("=" * 60)
    print("PHASE B TRAINING (data + norm + Hutchinson PDE)")
    print("=" * 60)
    model, keff = trainer.train(x, y, z, phi_true, D, Sigma_a, Sigma_f, nu, epochs=EPOCHS)

    # ------------------------------------------------------------
    # Save model
    # ------------------------------------------------------------
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"✅ Phase B model saved to {MODEL_SAVE_PATH}")
    print(f"✅ Learned keff = {keff.item():.4f}")