import Mathlib

open ComplexConjugate Complex Finset

noncomputable section

namespace AutofocusCanon

variable {ι : Type*} [Fintype ι]

def phasor (x : ℂ) : ℂ := x / (‖x‖ : ℂ)

lemma phasor_mul {v : ℂ} (hv : ‖v‖ = 1) (x : ℂ) : phasor (v * x) = v * phasor x := by
  simp only [phasor, norm_mul, hv, one_mul, mul_div_assoc]

lemma conj_exp_mul_I (x : ℝ) : conj (exp (x * I)) = exp (-(x * I)) := by
  rw [← exp_conj, map_mul, conj_ofReal, conj_I, mul_neg]

/-- Spectral lag-1 correlation, summed over range lines and channels `ι`. -/
def r (Z : ι → ℕ → ℂ) (k : ℕ) : ℂ := ∑ c, Z c (k + 1) * conj (Z c k)

/-- `Z'(k) = Z(k) · conj(∏_{m<k} r(m)/|r(m)|)`, i.e. `Z(k) e^{-j φ̂(k)}`. -/
def canon (Z : ι → ℕ → ℂ) : ι → ℕ → ℂ :=
  fun c k => Z c k * conj (∏ m ∈ range k, phasor (r Z m))

/-- An arbitrary azimuth phase error `e^{jφ(k)}`, shared by all range lines and channels. -/
def err (φ : ℕ → ℝ) (Z : ι → ℕ → ℂ) : ι → ℕ → ℂ := fun c k => exp (φ k * I) * Z c k

lemma r_err (φ : ℕ → ℝ) (Z : ι → ℕ → ℂ) (m : ℕ) :
    r (err φ Z) m = exp (((φ (m + 1) - φ m : ℝ)) * I) * r Z m := by
  simp only [r, err, Finset.mul_sum, map_mul, conj_exp_mul_I]
  refine Finset.sum_congr rfl fun c _ => ?_
  have : exp (φ (m + 1) * I) * exp (-(φ m * I)) = exp ((φ (m + 1) - φ m : ℝ) * I) := by
    rw [← exp_add]; congr 1; push_cast; ring
  rw [← this]; ring

/-- Section 2.4: `canon(P_φ Z) = e^{jφ(0)} canon(Z)` for every phase error `φ`. -/
theorem canon_err (φ : ℕ → ℝ) (Z : ι → ℕ → ℂ) (c : ι) (k : ℕ) :
    canon (err φ Z) c k = exp (φ 0 * I) * canon Z c k := by
  simp only [canon, r_err, phasor_mul (norm_exp_ofReal_mul_I _), Finset.prod_mul_distrib,
    ← exp_sum]
  have hsum : ∑ m ∈ range k, ((φ (m + 1) - φ m : ℝ) : ℂ) * I = ((φ k - φ 0 : ℝ) : ℂ) * I := by
    rw [← Finset.sum_mul]; congr 1; push_cast; exact Finset.sum_range_sub (fun m => (φ m : ℂ)) k
  rw [hsum, map_mul, conj_exp_mul_I]
  simp only [err]
  have : exp (φ k * I) * exp (-(((φ k - φ 0 : ℝ) : ℂ) * I)) = exp (φ 0 * I) := by
    rw [← exp_add]; congr 1; push_cast; ring
  rw [← this]; ring

end AutofocusCanon

end
