import Mathlib

open Matrix

namespace HeisenbergNoGo

variable {N : ℕ} [NeZero N]
variable {K : Type*} [Field K] {R : Type*} [Ring R] [Algebra K R]

def shift (N : ℕ) [NeZero N] (R : Type*) [Ring R] : Matrix (Fin N) (Fin N) R :=
  Matrix.of fun i j => if i = j + 1 then 1 else 0

def modulation (N : ℕ) (R : Type*) [Ring R] [Algebra K R] (ζ : K) : Matrix (Fin N) (Fin N) R :=
  diagonal fun n => algebraMap K R (ζ ^ (n : ℕ))

lemma mul_shift_apply (A : Matrix (Fin N) (Fin N) R) (i j : Fin N) :
    (A * shift N R) i j = A i (j + 1) := by
  simp only [shift, Matrix.mul_apply, of_apply, mul_ite, mul_one, mul_zero]
  rw [Finset.sum_ite_eq' Finset.univ (j + 1)]
  simp

lemma shift_mul_apply (A : Matrix (Fin N) (Fin N) R) (i j : Fin N) :
    (shift N R * A) i j = A (i - 1) j := by
  simp only [shift, Matrix.mul_apply, of_apply, ite_mul, one_mul, zero_mul]
  have h : ∀ l : Fin N, (i = l + 1) ↔ (l = i - 1) := fun l => by
    constructor
    · rintro rfl; simp
    · rintro rfl; simp
  simp_rw [h]
  rw [Finset.sum_ite_eq' Finset.univ (i - 1)]
  simp

omit [NeZero N] in
lemma offDiag_eq_zero {ζ : K} (hζ : IsPrimitiveRoot ζ N) (A : Matrix (Fin N) (Fin N) R)
    (hM : A * modulation N R ζ = modulation N R ζ * A) {i j : Fin N} (hij : i ≠ j) :
    A i j = 0 := by
  have h := congrFun (congrFun hM i) j
  simp only [modulation, mul_diagonal, diagonal_mul] at h
  rw [← Algebra.commutes, ← Algebra.smul_def, ← Algebra.smul_def] at h
  have hsub : (ζ ^ (i : ℕ) - ζ ^ (j : ℕ)) • A i j = 0 := by
    rw [sub_smul, h, sub_self]
  have hne : ζ ^ (i : ℕ) - ζ ^ (j : ℕ) ≠ 0 := by
    intro h0
    exact hij (Fin.ext (hζ.pow_inj i.isLt j.isLt (sub_eq_zero.mp h0)))
  exact (smul_eq_zero.mp hsub).resolve_left hne

lemma diag_const (A : Matrix (Fin N) (Fin N) R) (hT : A * shift N R = shift N R * A)
    (i : Fin N) : A i i = A 0 0 := by
  have step : ∀ k : Fin N, A (k + 1) (k + 1) = A k k := fun k => by
    have h := congrFun (congrFun hT (k + 1)) k
    rw [mul_shift_apply, shift_mul_apply, add_sub_cancel_right] at h
    exact h
  open Fin.NatCast in
  have hn : ∀ n : ℕ, A (n : Fin N) (n : Fin N) = A 0 0 := by
    intro n
    induction n with
    | zero => simp
    | succ n ih => rw [Nat.cast_succ, step, ih]
  simpa using hn i

/-- Proposition 3: a matrix commuting with the cyclic shift and with modulation by a primitive
`N`-th root of unity is `diag(c, …, c)`. -/
theorem no_go {ζ : K} (hζ : IsPrimitiveRoot ζ N) (A : Matrix (Fin N) (Fin N) R)
    (hT : A * shift N R = shift N R * A)
    (hM : A * modulation N R ζ = modulation N R ζ * A) :
    A = diagonal fun _ => A 0 0 := by
  ext i j
  by_cases hij : i = j
  · subst hij
    simp [diag_const A hT]
  · simp [diagonal_apply_ne _ hij, offDiag_eq_zero hζ A hM hij]

/-- Single channel: `A = c • I`. -/
theorem no_go_complex {ζ : ℂ} (hζ : IsPrimitiveRoot ζ N) (A : Matrix (Fin N) (Fin N) ℂ)
    (hT : A * shift N ℂ = shift N ℂ * A)
    (hM : A * modulation N ℂ ζ = modulation N ℂ ζ * A) :
    ∃ c : ℂ, A = c • (1 : Matrix (Fin N) (Fin N) ℂ) := by
  refine ⟨A 0 0, ?_⟩
  rw [no_go hζ A hT hM]
  ext i j
  by_cases hij : i = j <;> simp [hij]

/-- `C` channels (entries are `C × C` blocks): `A = I_N ⊗ B`. -/
theorem no_go_channels {C : ℕ} {ζ : ℂ} (hζ : IsPrimitiveRoot ζ N)
    (A : Matrix (Fin N) (Fin N) (Matrix (Fin C) (Fin C) ℂ))
    (hT : A * shift N _ = shift N _ * A)
    (hM : A * modulation N _ ζ = modulation N _ ζ * A) :
    ∃ B : Matrix (Fin C) (Fin C) ℂ, A = diagonal fun _ => B :=
  ⟨A 0 0, no_go hζ A hT hM⟩

example : IsPrimitiveRoot (Complex.exp (2 * Real.pi * Complex.I / N)) N :=
  Complex.isPrimitiveRoot_exp N (NeZero.ne N)

end HeisenbergNoGo
