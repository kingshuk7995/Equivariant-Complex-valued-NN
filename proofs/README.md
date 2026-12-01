# Proofs

This contains the LEAN 4 verified proofs for the arguments in section 2 of WRITEUP.

# Readable Proof

## Proposition 1: phase-equivariant polyphase sampling

Each polyphase component `Poly_k` is linear, so `Poly_k(u z) = u Poly_k(z)` for a unit `u`. The selector score ignores the global phase, so `z` and `u z` give the same logits and the same chosen index `k*`. Hence `PD(u z) = Poly_{k*}(u z) = u PD(z)`, and the same holds after up-sampling, which is also linear.

The layers keep this property:
- A bias breaks it: with `u = -1`, `A(-z) + b = -(A z + b)` forces `b = -b`, so `b = 0`.
- modReLU and magnitude normalisation scale `z` by a real factor that depends only on `|z|`, and `|u z| = |z|`.
- A Hermitian product is invariant: `(u a) conj(u b) = |u|² a conj(b) = a conj(b)`.

## Proposition 2: Hermitian products generate the invariants

A monomial `z^A conj(z)^B` picks up `u^|A| conj(u)^|B| = u^(|A|-|B|)` under `z → u z`.

Average an invariant polynomial over the `D`-th roots of unity, with `D` larger than every degree. The average of `ω^(k(|A|-|B|))` is 1 when `|A| = |B|` and, by the geometric sum, 0 otherwise. So the polynomial equals its balanced part.

A balanced monomial pairs each `z_i` with a `conj(z_j)`, so it is a product of Hermitian products `z_i conj(z_j)`.

**Separation.** If `z z^H = w w^H` and `z ≠ 0`, pick `z_i ≠ 0`. The diagonal gives `|w_i| = |z_i|`. The entries `(k, i)` give `w_k conj(w_i) = z_k conj(z_i)`, so `w_k = u z_k` with `u = w_i / z_i` and `|u| = 1`. If `z = 0`, the diagonal forces `w = 0`.

**Norm.** `Σ_ij |z_i|² |z_j|² = (Σ_i |z_i|²)²`, so `‖z z^H‖_F = ‖z‖²`.

**Polarization.** Expanding `|a + j^k b|² = (a + j^k b)(conj(a) + conj(j^k) conj(b))` and summing with weights `j^k` for `k = 0..3` cancels every term except `4 a conj(b)`.

## Proposition 3: Heisenberg no-go

Let `A` commute with the cyclic shift `T` and with the modulation `M = diag(1, ζ, ζ², …)`, where `ζ` is a primitive `N`-th root of unity.

- From `A M = M A`: `ζ^j A_ij = ζ^i A_ij`. For `i ≠ j`, `ζ^i ≠ ζ^j`, so `A_ij = 0`.
- From `A T = T A`: `A_(i+1)(j+1) = A_ij`, so every diagonal entry equals `A_00`.

Hence `A = c I`. If the entries are `C × C` channel blocks, the same argument gives `A = I_N ⊗ B`.

## Proposition 4: lag-1 Doppler canonicalisation

A ramp `e^(j ω·n)` multiplies each term `z[n] conj(z[n+e])` of the lag-`e` correlation by `e^(-j ω·e)`. So the correlation along each axis rotates by `e^(-j ω_a)`, and so does its unit phasor `R / |R|`.

The canonicaliser multiplies `z[n]` by `phasor_0^(n_0) phasor_1^(n_1)`. After a ramp this factor gains `e^(-j ω·n)`, which cancels the ramp exactly, for any real frequencies.

On a circular grid the correlation does not change under a shift. With a phasor quantised to an `N`-th root of unity `q`, `q^((n+s) mod N) = q^n q^s`. So the canonical image of a shifted input is the shifted canonical image times the global phase `q^(-s)`.

## Autofocus canonicalisation

A phase error `e^(jφ(k))` multiplies the spectral lag-1 correlation `r(k)` by `e^(j(φ(k+1)-φ(k)))`. The product of the phasors over `m < k` telescopes to `e^(j(φ(k)-φ(0)))` times the original product. Multiplying `Z(k) e^(jφ(k))` by the conjugate leaves `e^(jφ(0)) canon(Z)(k)`: the error is removed up to one global phase.
