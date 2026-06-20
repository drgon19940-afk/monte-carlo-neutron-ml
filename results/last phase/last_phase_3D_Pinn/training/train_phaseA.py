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

# Get script directory and project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

# Now we can import from pinn_models, etc.
from pinn_models.pinn import PINN
from pinn_models.distance_constraint import DistanceConstraint

class PhaseATrainer:
    def __init__(self, model, distance_constraint, learning_rate=1e-3):
        self.model = model
        self.dc = distance_constraint
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=20)

    def load_flux_data(self, csv_path):
        df = pd.read_csv(csv_path)
        x = torch.tensor(df['x'].values, dtype=torch.float32)
        y = torch.tensor(df['y'].values, dtype=torch.float32)
        z = torch.tensor(df['z'].values, dtype=torch.float32)
        phi_true = torch.tensor(df['phi_true'].values, dtype=torch.float32)
        return x, y, z, phi_true

    def train(self, x, y, z, phi_true, epochs=100):
        for epoch in range(epochs):
            self.model.train()
            self.optimizer.zero_grad()

            coords = torch.stack([x, y, z], dim=1)
            raw_flux = self.model(coords).squeeze()
            phi_pred = self.dc.constrained_flux(raw_flux, x, y, z)

            loss_data = nn.MSELoss()(phi_pred, phi_true)
            loss_norm = (torch.mean(phi_pred) - 1.0) ** 2
            loss = loss_data + 0.1 * loss_norm

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Loss = {loss.item():.6f}, "
                      f"Data = {loss_data.item():.6f}, "
                      f"Norm = {loss_norm.item():.6f}")

            self.scheduler.step(loss)

        return self.model


if __name__ == "__main__":
    # Paths relative to project root
    DATA_PATH = os.path.join(PROJECT_ROOT, "data", "validation_flux.csv")
    MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models_weights", "phaseA_model.pt")
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    EPOCHS = 100
    LEARNING_RATE = 1e-3
    HIDDEN_DIM = 128
    NUM_LAYERS = 6

    # Load data
    df = pd.read_csv(DATA_PATH)
    x = torch.tensor(df['x'].values, dtype=torch.float32)
    y = torch.tensor(df['y'].values, dtype=torch.float32)
    z = torch.tensor(df['z'].values, dtype=torch.float32)
    phi_true = torch.tensor(df['phi_true'].values, dtype=torch.float32)

    # Create model and trainer
    model = PINN(hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
    dc = DistanceConstraint(L=20.0)
    trainer = PhaseATrainer(model, dc, learning_rate=LEARNING_RATE)

    print("=" * 60)
    print("PHASE A TRAINING (data + normalisation, no PDE)")
    print("=" * 60)
    trainer.train(x, y, z, phi_true, epochs=EPOCHS)

    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"✅ Phase A model saved to {MODEL_SAVE_PATH}")