import Mathlib

open ComplexConjugate Complex

noncomputable section

namespace DopplerCanon

variable {ι : Type*} [Fintype ι]

def phasor (x : ℂ) : ℂ := x / (‖x‖ : ℂ)

lemma phasor_mul {v : ℂ} (hv : ‖v‖ = 1) (x : ℂ) : phasor (v * x) = v * phasor x := by
  simp only [phasor, norm_mul, hv, one_mul, mul_div_assoc]

lemma conj_exp_mul_I (x : ℝ) : conj (exp (x * I)) = exp (-(x * I)) := by
  rw [← exp_conj, map_mul, conj_ofReal, conj_I, mul_neg]

/-- Lag-`e` correlation over a finite window `S`, summed over channels. -/
def lag (S : Finset (ℤ × ℤ)) (e : ℤ × ℤ) (z : ι → ℤ × ℤ → ℂ) : ℂ :=
  ∑ c, ∑ n ∈ S, z c n * conj (z c (n + e))

/-- A linear phase ramp `exp(j(ω₀ n₀ + ω₁ n₁))` with real (possibly off-grid) frequencies. -/
def ramp (ω₀ ω₁ : ℝ) (z : ι → ℤ × ℤ → ℂ) : ι → ℤ × ℤ → ℂ :=
  fun c n => exp (((ω₀ * n.1 + ω₁ * n.2 : ℝ)) * I) * z c n

/-- Unquantised canonicalisation: demodulate by the two lag-1 phasors. -/
def canon (S : Finset (ℤ × ℤ)) (z : ι → ℤ × ℤ → ℂ) : ι → ℤ × ℤ → ℂ :=
  fun c n => z c n * phasor (lag S (1, 0) z) ^ n.1 * phasor (lag S (0, 1) z) ^ n.2

lemma lag_ramp (S : Finset (ℤ × ℤ)) (e : ℤ × ℤ) (ω₀ ω₁ : ℝ) (z : ι → ℤ × ℤ → ℂ) :
    lag S e (ramp ω₀ ω₁ z) = exp (-(((ω₀ * e.1 + ω₁ * e.2 : ℝ)) * I)) * lag S e z := by
  simp only [lag, ramp, Finset.mul_sum]
  refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun n _ => ?_
  rw [map_mul, conj_exp_mul_I]
  have : exp ((ω₀ * n.1 + ω₁ * n.2 : ℝ) * I) * exp (-((ω₀ * (n + e).1 + ω₁ * (n + e).2 : ℝ) * I)) =
      exp (-((ω₀ * e.1 + ω₁ * e.2 : ℝ) * I)) := by
    rw [← exp_add]; congr 1; push_cast [Prod.fst_add, Prod.snd_add]; ring
  rw [← this]; ring

/-- Proposition 4: the canonicaliser removes any linear ramp exactly. -/
theorem canon_ramp (S : Finset (ℤ × ℤ)) (ω₀ ω₁ : ℝ) (z : ι → ℤ × ℤ → ℂ) :
    canon S (ramp ω₀ ω₁ z) = canon S z := by
  funext c n
  simp only [canon, lag_ramp]
  rw [phasor_mul (by rw [← neg_mul, ← ofReal_neg]; exact norm_exp_ofReal_mul_I _),
    phasor_mul (by rw [← neg_mul, ← ofReal_neg]; exact norm_exp_ofReal_mul_I _)]
  simp only [ramp, mul_zpow, ← exp_int_mul]
  have : exp ((ω₀ * n.1 + ω₁ * n.2 : ℝ) * I) *
      exp (n.1 * -((ω₀ * ((1, 0) : ℤ × ℤ).1 + ω₁ * ((1, 0) : ℤ × ℤ).2 : ℝ) * I)) *
      exp (n.2 * -((ω₀ * ((0, 1) : ℤ × ℤ).1 + ω₁ * ((0, 1) : ℤ × ℤ).2 : ℝ) * I)) = 1 := by
    rw [← exp_add, ← exp_add, ← exp_zero]; congr 1; push_cast; ring
  linear_combination (z c n * phasor (lag S (1, 0) z) ^ n.1 * phasor (lag S (0, 1) z) ^ n.2) * this

/-! Circular grid, quantised phasor: shift gives shift times a global phase. -/

variable {N : ℕ} [NeZero N]

def clag (z : ι → ZMod N → ℂ) : ℂ := ∑ c, ∑ n, z c n * conj (z c (n + 1))

def cshift (s : ZMod N) (z : ι → ZMod N → ℂ) : ι → ZMod N → ℂ := fun c n => z c (n + s)

def qcanon (Q : ℂ → ℂ) (z : ι → ZMod N → ℂ) : ι → ZMod N → ℂ :=
  fun c n => z c n * Q (clag z) ^ n.val

lemma clag_shift (s : ZMod N) (z : ι → ZMod N → ℂ) : clag (cshift s z) = clag z := by
  simp only [clag, cshift]
  refine Finset.sum_congr rfl fun c _ => ?_
  exact Fintype.sum_equiv (Equiv.addRight s) _ _ fun n => by simp [add_right_comm]

theorem qcanon_shift (Q : ℂ → ℂ) (hQ : ∀ x, Q x ^ N = 1) (s : ZMod N)
    (z : ι → ZMod N → ℂ) (c : ι) (n : ZMod N) :
    qcanon Q (cshift s z) c n * Q (clag z) ^ s.val = qcanon Q z c (n + s) := by
  simp only [qcanon, clag_shift, cshift]
  rw [ZMod.val_add, ← pow_eq_pow_mod _ (hQ _), pow_add]
  ring

end DopplerCanon

end
