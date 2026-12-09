import Mathlib

/-!
Correctness of the rotated-domain GEMV in `E8Linear`: the kernel computes (Ŵ Rᵀ)(R x) with R = H D,
which equals Ŵ x exactly in real arithmetic, so quantization is the only source of error.
Check with `lake env lean E8Rotation.lean` in a Mathlib project.
-/

open Matrix

theorem rot_orthogonal {n : Type*} [Fintype n] [DecidableEq n]
    (H D : Matrix n n ℝ) (hHt : Hᵀ = H) (hDt : Dᵀ = D) (hH : H * H = 1) (hD : D * D = 1) :
    (H * D)ᵀ * (H * D) = 1 := by
  rw [transpose_mul, hHt, hDt, Matrix.mul_assoc, ← Matrix.mul_assoc H H D, hH, Matrix.one_mul, hD]

theorem rot_invariant {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n]
    (W : Matrix m n ℝ) (R : Matrix n n ℝ) (hR : Rᵀ * R = 1) (x : n → ℝ) :
    (W * Rᵀ) *ᵥ (R *ᵥ x) = W *ᵥ x := by
  rw [mulVec_mulVec, Matrix.mul_assoc, hR, Matrix.mul_one]
