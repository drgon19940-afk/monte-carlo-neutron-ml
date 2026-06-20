import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn.functional as F


class Laplacian:
    def __init__(self, distance_constraint, chunk_size=256):
        self.dc = distance_constraint
        self.chunk_size = chunk_size

    def exact_laplacian(self, model, x, y, z):
        n_points = len(x)
        laplacian = torch.zeros(n_points, device=x.device)

        for i in range(0, n_points, self.chunk_size):
            end = min(i + self.chunk_size, n_points)
            x_chunk = x[i:end].clone().detach().requires_grad_(True)
            y_chunk = y[i:end].clone().detach().requires_grad_(True)
            z_chunk = z[i:end].clone().detach().requires_grad_(True)

            coords = torch.stack([x_chunk, y_chunk, z_chunk], dim=1)
            raw_flux = model(coords).squeeze()
            phi = self.dc.constrained_flux(raw_flux, x_chunk, y_chunk, z_chunk)

            # First derivatives
            grad_x = torch.autograd.grad(phi.sum(), x_chunk, create_graph=True, retain_graph=True)[0]
            grad_y = torch.autograd.grad(phi.sum(), y_chunk, create_graph=True, retain_graph=True)[0]
            grad_z = torch.autograd.grad(phi.sum(), z_chunk, create_graph=True, retain_graph=True)[0]

            # Combine gradient sums into a single scalar
            combined = grad_x.sum() + grad_y.sum() + grad_z.sum()

            # Second derivatives: compute all three in one autograd call
            lap_x, lap_y, lap_z = torch.autograd.grad(
                combined, (x_chunk, y_chunk, z_chunk), create_graph=False
            )
            laplacian_chunk = lap_x + lap_y + lap_z
            laplacian[i:end] = laplacian_chunk.detach()

        return laplacian

    def hutchinson_laplacian(self, model, x, y, z, n_vectors=1):
        n_points = len(x)
        laplacian_est = torch.zeros(n_points, device=x.device)

        for _ in range(n_vectors):
            v = 2 * torch.randint(0, 2, (n_points, 3), device=x.device).float() - 1
            coords = torch.stack([x, y, z], dim=1)
            coords = coords.clone().detach().requires_grad_(True)

            raw_flux = model(coords).squeeze()
            phi = self.dc.constrained_flux(raw_flux, coords[:, 0], coords[:, 1], coords[:, 2])

            grad = torch.autograd.grad(phi.sum(), coords, create_graph=True, retain_graph=True)[0]

            hv = torch.autograd.grad(
                (grad * v).sum(), coords, create_graph=False
            )[0]

            laplacian_est += (hv * v).sum(dim=1)

        return laplacian_est / n_vectors

    def full_laplacian(self, model, x, y, z, method='exact', n_vectors=1):
        if method == 'exact':
            return self.exact_laplacian(model, x, y, z)
        else:
            return self.hutchinson_laplacian(model, x, y, z, n_vectors)