import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"

import torch
from physics.laplacian import Laplacian


class PDE_Residual:
    def __init__(self, laplacian, distance_constraint):
        self.laplacian = laplacian
        self.dc = distance_constraint

    def compute_residual(self, model, x, y, z, D, Sigma_a, Sigma_f, nu, keff):
        coords = torch.stack([x, y, z], dim=1)
        raw_flux = model(coords).squeeze()
        phi = self.dc.constrained_flux(raw_flux, x, y, z)

        lap_phi = self.laplacian.full_laplacian(model, x, y, z, method='exact')
        residual = -D * lap_phi + Sigma_a * phi - (nu * Sigma_f / keff) * phi
        return residual

    def loss_pde(self, model, x, y, z, D, Sigma_a, Sigma_f, nu, keff):
        residual = self.compute_residual(model, x, y, z, D, Sigma_a, Sigma_f, nu, keff)
        return torch.mean(residual ** 2)

    def loss_interface(self, model, x, y, z, D_fuel, D_reflector):
        coords = torch.stack([x, y, z], dim=1)
        raw_flux = model(coords).squeeze()
        phi = self.dc.constrained_flux(raw_flux, x, y, z)

        eps = 0.01
        coords_fuel = torch.stack([x + eps, y, z], dim=1)
        raw_fuel = model(coords_fuel).squeeze()
        phi_fuel = self.dc.constrained_flux(raw_fuel, x + eps, y, z)

        coords_ref = torch.stack([x - eps, y, z], dim=1)
        raw_ref = model(coords_ref).squeeze()
        phi_ref = self.dc.constrained_flux(raw_ref, x - eps, y, z)

        flux_jump = phi - (phi_fuel + phi_ref) / 2
        grad_fuel = (phi - phi_fuel) / eps
        grad_ref = (phi_ref - phi) / eps
        current_jump = D_fuel * grad_fuel - D_reflector * grad_ref

        return torch.mean(flux_jump ** 2) + torch.mean(current_jump ** 2)