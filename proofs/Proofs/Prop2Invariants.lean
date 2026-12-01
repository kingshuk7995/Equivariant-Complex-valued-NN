import Mathlib

open ComplexConjugate Finset

noncomputable section

namespace HermitianInvariants

variable {n : Type*}

lemma conj_eq_inv {u : ℂ} (hu : ‖u‖ = 1) : conj u = u⁻¹ := by
  rw [Complex.inv_def, Complex.normSq_eq_norm_sq, hu]; simp

/-- The monomial `z^A · conj(z)^B`, with multi-indices as multisets. -/
def mono (A B : Multiset n) (z : n → ℂ) : ℂ :=
  (A.map z).prod * (B.map fun i => conj (z i)).prod

lemma mono_smul (A B : Multiset n) (u : ℂ) (z : n → ℂ) :
    mono A B (fun i => u * z i) = u ^ A.card * conj u ^ B.card * mono A B z := by
  simp only [mono, map_mul, Multiset.prod_map_mul, Multiset.map_const', Multiset.prod_replicate]
  ring

/-- Balanced monomials are products of Hermitian pairs `z_i · conj(z_j)`. -/
theorem balanced_hermitian (A B : Multiset n) (h : A.card = B.card) :
    ∃ L : List (n × n), ∀ z : n → ℂ, mono A B z = (L.map fun p => z p.1 * conj (z p.2)).prod := by
  induction A using Multiset.induction_on generalizing B with
  | empty =>
    have : B = 0 := Multiset.card_eq_zero.mp (by simpa using h.symm)
    exact ⟨[], fun z => by simp [mono, this]⟩
  | cons a A ih =>
    obtain ⟨b, hb⟩ : ∃ b, b ∈ B := Multiset.card_pos_iff_exists_mem.mp (by simp at h; omega)
    obtain ⟨B', rfl⟩ := Multiset.exists_cons_of_mem hb
    obtain ⟨L, hL⟩ := ih B' (by simpa using h)
    refine ⟨(a, b) :: L, fun z => ?_⟩
    rw [List.map_cons, List.prod_cons, ← hL]
    simp only [mono, Multiset.map_cons, Multiset.prod_cons]
    ring

/-- Proposition 2 (generators): a phase-invariant polynomial in `z, conj z` equals its balanced
part, so it is a polynomial in the Hermitian products. -/
theorem invariant_eq_balanced (F : Finset (Multiset n × Multiset n)) (c : Multiset n × Multiset n → ℂ)
    (hinv : ∀ u : ℂ, ‖u‖ = 1 → ∀ z : n → ℂ,
      ∑ m ∈ F, c m * mono m.1 m.2 (fun i => u * z i) = ∑ m ∈ F, c m * mono m.1 m.2 z)
    (z : n → ℂ) :
    ∑ m ∈ F, c m * mono m.1 m.2 z =
      ∑ m ∈ F with m.1.card = m.2.card, c m * mono m.1 m.2 z := by
  set D : ℕ := 1 + ∑ m ∈ F, (m.1.card + m.2.card) with hD
  have hD0 : D ≠ 0 := by omega
  have hlt : ∀ m ∈ F, m.1.card < D ∧ m.2.card < D := fun m hm => by
    have := Finset.single_le_sum (f := fun m : Multiset n × Multiset n => m.1.card + m.2.card)
      (fun _ _ => Nat.zero_le _) hm
    omega
  set ω := Complex.exp (2 * Real.pi * Complex.I / D)
  have hω : IsPrimitiveRoot ω D := Complex.isPrimitiveRoot_exp D hD0
  have hω1 : ‖ω‖ = 1 := by
    show ‖Complex.exp (2 * Real.pi * Complex.I / D)‖ = 1
    rw [show (2 * Real.pi * Complex.I / D : ℂ) = ((2 * Real.pi / D : ℝ) : ℂ) * Complex.I by
      push_cast; ring]
    exact Complex.norm_exp_ofReal_mul_I _
  have hω0 : ω ≠ 0 := Complex.exp_ne_zero _
  have key : ∀ m ∈ F, ∑ k ∈ range D, (ω ^ m.1.card * conj ω ^ m.2.card) ^ k =
      if m.1.card = m.2.card then (D : ℂ) else 0 := by
    intro m hm
    rw [conj_eq_inv hω1, inv_pow]
    split_ifs with h
    · rw [h, mul_inv_cancel₀ (pow_ne_zero _ hω0)]; simp
    · have hg : ω ^ m.1.card * (ω ^ m.2.card)⁻¹ ≠ 1 := by
        intro h1
        exact h (hω.pow_inj (hlt m hm).1 (hlt m hm).2 (by
          rwa [mul_inv_eq_one₀ (pow_ne_zero _ hω0)] at h1))
      have hD1 : (ω ^ m.1.card * (ω ^ m.2.card)⁻¹) ^ D = 1 := by
        rw [mul_pow, inv_pow, ← pow_mul, ← pow_mul, mul_comm m.1.card, mul_comm m.2.card,
          pow_mul, pow_mul, hω.pow_eq_one]
        simp
      rw [geom_sum_eq hg, hD1]
      simp
  have hsum : (D : ℂ) * ∑ m ∈ F, c m * mono m.1 m.2 z =
      ∑ k ∈ range D, ∑ m ∈ F, c m * mono m.1 m.2 (fun i => ω ^ k * z i) := by
    rw [Finset.sum_congr rfl fun k _ => hinv (ω ^ k) (by rw [norm_pow, hω1, one_pow]) z]
    simp
  have hexp : ∑ k ∈ range D, ∑ m ∈ F, c m * mono m.1 m.2 (fun i => ω ^ k * z i) =
      ∑ m ∈ F, c m * mono m.1 m.2 z * ∑ k ∈ range D, (ω ^ m.1.card * conj ω ^ m.2.card) ^ k := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [mono_smul, map_pow]
    ring
  rw [hexp] at hsum
  have : (D : ℂ) * ∑ m ∈ F, c m * mono m.1 m.2 z =
      (D : ℂ) * ∑ m ∈ F, if m.1.card = m.2.card then c m * mono m.1 m.2 z else 0 := by
    rw [hsum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun m hm => ?_
    rw [key m hm]
    split_ifs <;> ring
  rw [Finset.sum_filter]
  exact mul_left_cancel₀ (by exact_mod_cast hD0) this

/-- Proposition 2 (separation): `z z^H = w w^H` iff `w = u z` for a unit `u`. -/
theorem gram_separates (z w : n → ℂ) :
    (∀ i j, z i * conj (z j) = w i * conj (w j)) ↔ ∃ u : ℂ, ‖u‖ = 1 ∧ w = fun i => u * z i := by
  constructor
  · intro h
    by_cases hz : ∀ i, z i = 0
    · refine ⟨1, by simp, funext fun i => ?_⟩
      have := h i i
      rw [hz i, zero_mul, Complex.mul_conj, eq_comm] at this
      simpa [hz i] using this
    push Not at hz
    obtain ⟨i₀, hi₀⟩ := hz
    have h0 := h i₀ i₀
    have hnorm : ‖w i₀‖ = ‖z i₀‖ := by
      rw [Complex.mul_conj, Complex.mul_conj, Complex.normSq_eq_norm_sq,
        Complex.normSq_eq_norm_sq] at h0
      have := congrArg Complex.re h0
      simp only [Complex.ofReal_re] at this
      nlinarith [norm_nonneg (w i₀), norm_nonneg (z i₀)]
    refine ⟨w i₀ / z i₀, by rw [norm_div, hnorm, div_self (norm_ne_zero_iff.mpr hi₀)], ?_⟩
    funext k
    have hk := h k i₀
    have hc : conj (z i₀) ≠ 0 := by simpa using hi₀
    rw [div_mul_eq_mul_div, eq_div_iff hi₀]
    apply mul_left_cancel₀ hc
    linear_combination w k * h0 - w i₀ * hk
  · rintro ⟨u, hu, rfl⟩ i j
    have h : u * conj u = 1 := by
      rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, hu]; simp
    calc z i * conj (z j) = (u * conj u) * (z i * conj (z j)) := by rw [h, one_mul]
      _ = u * z i * conj (u * z j) := by rw [map_mul]; ring

/-- Properness: `‖z z^H‖_F = ‖z‖²`. -/
theorem gram_frobenius [Fintype n] (z : n → ℂ) :
    ∑ i, ∑ j, ‖z i * conj (z j)‖ ^ 2 = (∑ i, ‖z i‖ ^ 2) ^ 2 := by
  simp only [norm_mul, Complex.norm_conj, mul_pow]
  rw [sq, Finset.sum_mul_sum]

/-- Polarization identity: a Hermitian product is a signed sum of four squared magnitudes. -/
theorem polarization (a b : ℂ) :
    a * conj b = (1 / 4) * ∑ k ∈ range 4, Complex.I ^ k * (Complex.normSq (a + Complex.I ^ k * b) : ℂ) := by
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, ← Complex.mul_conj, map_add, map_mul,
    map_pow, Complex.conj_I]
  ring_nf
  have h3 : Complex.I ^ 3 = -Complex.I := by simp
  simp only [show Complex.I ^ 9 = Complex.I by simp, show Complex.I ^ 6 = -1 by simp,
    Complex.I_pow_four, h3, Complex.I_sq]
  ring

end HermitianInvariants

end
