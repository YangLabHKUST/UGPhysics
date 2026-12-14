"""Regression tests for the rule-based judge in Hugging Face discussion #2."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codes"))
from judge import Judger


class PhysicalConstantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.judge = Judger(strict_extract=True)

    def matches(self, pred, gold):
        return self.judge.auto_judge(
            rf"\boxed{{{pred}}}", rf"\boxed{{{gold}}}", precision=1e-2
        )

    def test_cavity_energy_663(self):
        gold = r"\frac{\pi^{2} \hbar^{2}}{2 m R^{2}}"
        self.assertFalse(self.matches(gold.replace(r"\hbar", "h"), gold))
        self.assertTrue(self.matches(r"\frac{\hbar^2\pi^2}{2mR^2}", gold))

    def test_different_constants_and_missing_factors(self):
        for pred, gold in [
            ("h", r"\hbar"),
            ("m_p", "m_n"),
            ("m_e", "m_p"),
            (r"\frac{m_p}{m_n}", r"\frac{m_n}{m_p}"),
            ("1", r"\hbar"),
            ("x", "Gx"),
            (r"h\omega", r"\hbar\omega"),
            (r"m_p, h", r"\hbar, m_p"),
        ]:
            with self.subTest(pred=pred, gold=gold):
                self.assertFalse(self.matches(pred, gold))

    def test_partial_matches_cannot_hide_a_changed_constant(self):
        # An identical RHS, a function argument or a parseable prefix can
        # otherwise fool the expression, interval or tuple checks.
        for gold in [
            r"\frac{k\hbar^{2}}{mg}=1-e^{-2ka}",
            r"\psi(x,t)=A\exp(-\hbar t)",
            r"\frac{1}{9}(5+4\cos\frac{3Vt}{\hbar})",
            r"\exp(-x)\prod_{i}\frac{1}{1-\exp(-\hbar\omega_i)}",
        ]:
            with self.subTest(gold=gold):
                self.assertFalse(self.matches(gold.replace(r"\hbar", "h"), gold))

    def test_equivalent_answers(self):
        for pred, gold in [
            ("m_{e}", "m_e"),
            (r"\omega\hbar", r"\hbar\omega"),
            (r"\frac{m_p}{m_n}", "m_p/m_n"),
            (r"m_p, \hbar", r"\hbar, m_{p}"),
            (r"\frac{\hbar}{\hbar}", "1"),
            ("1.001", "1.000"),
            ("1e-2", "0.01"),
            ("True", "T"),
            (r"\pi h", r"h\pi"),
            (r"\pi m_{e}", r"m_e\pi"),
            (r"1\cdot(\frac{eB}{2mc}\langle S_z\rangle)",
             r"\frac{eB}{2mc}\langle S_z\rangle"),
        ]:
            with self.subTest(pred=pred, gold=gold):
                self.assertTrue(self.matches(pred, gold))


if __name__ == "__main__":
    unittest.main()
