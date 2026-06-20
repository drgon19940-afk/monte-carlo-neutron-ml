# physics/constants.py
import numpy as np

def compute_keff(L, D, Sigma_a, Sigma_f, nu, dimensions=3):
    """
    Compute the analytic keff for a homogeneous rectangular reactor
    with zero flux boundary conditions (fundamental mode).
    dimensions: 1, 2, or 3 (for slab, rectangle, cube)
    """
    if dimensions == 1:
        B2 = (np.pi / L) ** 2
    elif dimensions == 2:
        B2 = 2 * (np.pi / L) ** 2
    elif dimensions == 3:
        B2 = 3 * (np.pi / L) ** 2
    else:
        raise ValueError("dimensions must be 1, 2, or 3")
    return nu * Sigma_f / (D * B2 + Sigma_a)