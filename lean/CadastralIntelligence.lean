/-!
# Cadastral Intelligence: Formal Algebraic Invariants (Lean 4)
-/

namespace CadastralIntelligence

theorem shift_compensation_cancels (x dx : Int) : (x + dx) - dx = x := by
  omega

theorem outside_area_zero_when_contained (bArea insideArea : Nat) (h : bArea = insideArea) :
    bArea - insideArea = 0 := by
  rw [h]
  exact Nat.sub_self insideArea

theorem priority_score_monotone (base extra : Nat) (h_pos : 0 < extra) :
    base < base + extra := by
  exact Nat.lt_add_of_pos_right h_pos

theorem tolerance_violation_preserved (tolSq s1Sq s2Sq : Nat)
    (h1 : tolSq < s1Sq) (h2 : s1Sq < s2Sq) :
    tolSq < s2Sq := by
  exact Nat.lt_trans h1 h2

end CadastralIntelligence
