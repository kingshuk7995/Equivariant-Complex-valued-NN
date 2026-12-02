import numpy as np

from toy_lps import LPSBlock, rand_c


def to32(obj, seen=None):
    seen = seen if seen is not None else set()
    if id(obj) in seen:
        return obj
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        return obj.astype(np.complex64 if np.iscomplexobj(obj) else np.float32)
    if isinstance(obj, list):
        return [to32(o, seen) for o in obj]
    if isinstance(obj, tuple):
        return tuple(to32(o, seen) for o in obj)
    if hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            setattr(obj, k, to32(v, seen))
    return obj


def oversampled(rng, H, factor):
    X = np.zeros((3, H, H), complex)
    k = H // (2 * factor)
    X[:, :k, :k] = rand_c(rng, 3, k, k)
    x = np.fft.ifft2(X, axes=(1, 2))
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def run(proj, inputs, label, n_models=4, n_inputs=150, H=32):
    flips = {p: 0 for p in ("pi/4", "pi/2", "pi")}
    dlog, gaps, total = [], [], 0
    for m in range(n_models):
        rng = np.random.default_rng(100 + m)
        net = to32(LPSBlock(rng, proj=proj))
        for _ in range(n_inputs):
            x = inputs(rng, H).astype(np.complex64)
            k0, lg0 = net.select(net.features(x))
            srt = np.sort(lg0)
            gaps.append((srt[-1] - srt[-2]) / (np.abs(lg0).max() + 1e-30))
            for name, phi in (("pi/4", np.pi / 4), ("pi/2", np.pi / 2), ("pi", np.pi)):
                r = np.complex64(np.exp(1j * phi))
                if name == "pi/2":
                    r = np.complex64(1j)
                if name == "pi":
                    r = np.complex64(-1)
                k1, lg1 = net.select(net.features(r * x))
                flips[name] += k1 != k0
                dlog.append(np.abs(lg1 - lg0).max() / (np.abs(lg0).max() + 1e-30))
            total += 1
    gaps = np.array(gaps)
    print(f"{label:28s} {proj:9s} rel.logit noise max {max(dlog):.1e} | "
          f"rel.top-2 gap: median {np.median(gaps):.1e}, min {gaps.min():.1e} | "
          + " ".join(f"flips@{k}={v / total:.2%}" for k, v in flips.items()))


if __name__ == "__main__":
    def white(rng, H):
        return rand_c(rng, 3, H, H)

    for proj in ("norm", "hermitian"):
        run(proj, white, "white complex Gaussian")
        run(proj, lambda rng, H: oversampled(rng, H, 4), "oversampled x4 (near ties)")
        run(proj, lambda rng, H: oversampled(rng, H, 8), "oversampled x8 (near ties)")
