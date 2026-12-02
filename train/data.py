import math

import torch

NUM_CLASSES = 6
CLASS_NAMES = ["surface", "dihedral", "volume", "coh-A", "coh-B", "improper-vol"]


def _chol(T):
    return torch.linalg.cholesky(T)


def class_factors(device):
    def coh(p1, p2, p3, rho):
        T = torch.zeros(3, 3, dtype=torch.complex128)
        T[0, 0], T[1, 1], T[2, 2] = p1, p2, p3
        c = rho * math.sqrt(p1 * p2)
        T[0, 1], T[1, 0] = c, c.conjugate()
        return T

    Ts = [
        torch.diag(torch.tensor([1.0, 0.1, 0.05])).to(torch.complex128),
        torch.diag(torch.tensor([0.1, 1.0, 0.05])).to(torch.complex128),
        torch.diag(torch.tensor([0.5, 0.5, 0.5])).to(torch.complex128),
        coh(0.6, 0.6, 0.05, 0.9 + 0j),
        coh(0.6, 0.6, 0.05, 0.9j),
        torch.diag(torch.tensor([0.5, 0.5, 0.5])).to(torch.complex128),
    ]
    return torch.stack([_chol(T) for T in Ts]).to(torch.complex64).to(device)  # (6,3,3)


def make_dataset(n, seed, phase_mode="random", size=64, n_seeds=6, device="cuda",
                 improper_ratio=0.3, n_classes=NUM_CLASSES, texture_shape=3.0):
    g = torch.Generator(device=device).manual_seed(seed)
    L = class_factors(device)

    # we generate toroidal Voronoi region labels
    pts = torch.rand(n, n_seeds, 2, generator=g, device=device) * size
    cls = torch.randint(0, n_classes, (n, n_seeds), generator=g, device=device)
    ii = torch.arange(size, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ii, ii, indexing="ij")
    dy = (yy[None, None] - pts[..., 0, None, None]).abs()
    dx = (xx[None, None] - pts[..., 1, None, None]).abs()
    dy = torch.minimum(dy, size - dy)
    dx = torch.minimum(dx, size - dx)
    nearest = (dy ** 2 + dx ** 2).argmin(1)  # (n,H,W)
    labels = torch.gather(cls, 1, nearest.flatten(1)).view(n, size, size)

    # we sample circular and improper complex speckle
    a = torch.randn(n, 3, size, size, generator=g, device=device)
    b = torch.randn(n, 3, size, size, generator=g, device=device)
    w_circ = torch.complex(a, b) / math.sqrt(2)
    w_impr = torch.complex(a, improper_ratio * b) / math.sqrt(1 + improper_ratio ** 2)
    w = torch.where((labels == 5)[:, None], w_impr, w_circ)

    Lp = L[labels]
    k = torch.einsum("nhwij,njhw->nihw", Lp, w)

    tau = torch.distributions.Gamma(texture_shape, texture_shape).sample((n, 1, size, size)).to(device)
    k = k * tau.sqrt()

    if phase_mode == "random":
        phi = torch.rand(n, 1, 1, 1, generator=g, device=device) * 2 * math.pi
        k = k * torch.polar(torch.ones_like(phi), phi)
    return k.to(torch.complex64), labels
