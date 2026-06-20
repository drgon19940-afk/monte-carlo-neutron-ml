"""
Hard boundary constraint via distance function.
Implements: phi = d_tilde * Softplus(raw_flux)
where d_tilde vanishes on the outer boundary.
"""
import os
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistanceConstraint(nn.Module):
    def __init__(self, L=20.0):
        """
        Args:
            L: side length of the cubic domain (cm)
        """
        super().__init__()
        self.L = L
        self.d_max = (L / 2) ** 6  # maximum distance at centre

    def d(self, x, y, z):
        """Distance function: d = x(L-x) * y(L-y) * z(L-z)"""
        return x * (self.L - x) * y * (self.L - y) * z * (self.L - z)

    def d_tilde(self, x, y, z):
        """Normalised distance function, max = 1 at centre"""
        return self.d(x, y, z) / self.d_max

    def grad_d_tilde(self, x, y, z):
        """
        Analytical gradient of d_tilde with respect to (x, y, z).
        Returns: (ddx, ddy, ddz)
        """
        ddx = (self.L - 2*x) * y * (self.L - y) * z * (self.L - z) / self.d_max
        ddy = x * (self.L - x) * (self.L - 2*y) * z * (self.L - z) / self.d_max
        ddz = x * (self.L - x) * y * (self.L - y) * (self.L - 2*z) / self.d_max
        return ddx, ddy, ddz

    def laplacian_d_tilde(self, x, y, z):
        """
        Analytical Laplacian of d_tilde.
        """
        term1 = -2 * y * (self.L - y) * z * (self.L - z)
        term2 = -2 * x * (self.L - x) * z * (self.L - z)
        term3 = -2 * x * (self.L - x) * y * (self.L - y)
        return (term1 + term2 + term3) / self.d_max

    def constrained_flux(self, raw_flux, x, y, z):
        """
        Apply hard constraint: phi = d_tilde * Softplus(raw_flux)
        """
        d_t = self.d_tilde(x, y, z)
        phi = d_t * F.softplus(raw_flux)
        return phi

    def forward(self, raw_flux, x, y, z):
        """
        Full forward pass with hard boundary constraint.
        """
        return self.constrained_flux(raw_flux, x, y, z)