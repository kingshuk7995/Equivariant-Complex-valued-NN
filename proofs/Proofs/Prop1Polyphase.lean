import Mathlib

open ComplexConjugate

noncomputable section

namespace Polyphase

variable {V W K L : Type*} [AddCommGroup V] [Module ℂ V] [AddCommGroup W] [Module ℂ W]

/-- Polyphase downsampling: keep the component chosen from the selector logits. -/
def pd (poly : K → V →ₗ[ℂ] W) (score : W → L) (select : (K → L) → K) (z : V) : W :=
  poly (select fun k => score (poly k z)) z

/-- Down- then up-sampling: the chosen component placed back on the full grid. -/
def pupd (poly : K → V →ₗ[ℂ] W) (up : K → W →ₗ[ℂ] V) (score : W → L)
    (select : (K → L) → K) (z : V) : V :=
  up (select fun k => score (poly k z)) (poly (select fun k => score (poly k z)) z)

/-- Proposition 1 (`U(1)` part): a phase-invariant selector score makes `PD` equivariant.
`select` is arbitrary (argmax, or a Gumbel sample with noise drawn independently of `z`). -/
theorem pd_equivariant (poly : K → V →ₗ[ℂ] W) (score : W → L) (select : (K → L) → K)
    (hscore : ∀ u : ℂ, ‖u‖ = 1 → ∀ w, score (u • w) = score w) {u : ℂ} (hu : ‖u‖ = 1)
    (z : V) : pd poly score select (u • z) = u • pd poly score select z := by
  simp only [pd, map_smul, hscore u hu]

theorem pupd_equivariant (poly : K → V →ₗ[ℂ] W) (up : K → W →ₗ[ℂ] V) (score : W → L)
    (select : (K → L) → K) (hscore : ∀ u : ℂ, ‖u‖ = 1 → ∀ w, score (u • w) = score w)
    {u : ℂ} (hu : ‖u‖ = 1) (z : V) :
    pupd poly up score select (u • z) = u • pupd poly up score select z := by
  simp only [pupd, map_smul, hscore u hu]

/-- A fixed bias breaks `U(1)` equivariance (take `u = -1`). -/
theorem bias_breaks (A : V →ₗ[ℂ] V) {b : V} (hb : b ≠ 0) (z : V) :
    ∃ u : ℂ, ‖u‖ = 1 ∧ A (u • z) + b ≠ u • (A z + b) := by
  refine ⟨-1, by simp, fun h => hb ?_⟩
  simp only [neg_smul, one_smul, map_neg, neg_add] at h
  have h' : b = -b := add_left_cancel h
  have h2 : (2 : ℂ) • b = 0 := by rw [two_smul]; exact eq_neg_iff_add_eq_zero.mp h'
  exact (smul_eq_zero.mp h2).resolve_left two_ne_zero

def modReLU (b : ℝ) (z : ℂ) : ℂ := ((max (‖z‖ + b) 0 / ‖z‖ : ℝ) : ℂ) * z

theorem modReLU_equivariant (b : ℝ) {u : ℂ} (hu : ‖u‖ = 1) (z : ℂ) :
    modReLU b (u * z) = u * modReLU b z := by
  simp only [modReLU, norm_mul, hu, one_mul]
  ring

/-- Magnitude normalisation: divide by the RMS magnitude, multiply by a real gain. -/
def magNorm {n : ℕ} (g : ℝ) (z : Fin n → ℂ) : Fin n → ℂ :=
  fun i => ((g / Real.sqrt ((∑ k, ‖z k‖ ^ 2) / n) : ℝ) : ℂ) * z i

theorem magNorm_equivariant {n : ℕ} (g : ℝ) {u : ℂ} (hu : ‖u‖ = 1) (z : Fin n → ℂ) :
    magNorm g (fun i => u * z i) = fun i => u * magNorm g z i := by
  funext i
  simp only [magNorm, norm_mul, hu, one_mul]
  ring

/-- The Hermitian product is phase invariant. -/
theorem hermitian_invariant {u : ℂ} (hu : ‖u‖ = 1) (a b : ℂ) :
    (u * a) * conj (u * b) = a * conj b := by
  have h : u * conj u = 1 := by
    rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, hu]; simp
  calc (u * a) * conj (u * b) = (u * conj u) * (a * conj b) := by rw [map_mul]; ring
    _ = a * conj b := by rw [h, one_mul]

end Polyphase

end
