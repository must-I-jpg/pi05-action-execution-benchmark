"""Analytic checks on synthetic inputs. These do not run a policy."""
import unittest
from analysis.metrics import holm, jerk_rms, matched_jerks, mcnemar_exact, wait_ticks


class MetricsTest(unittest.TestCase):
    def test_tick_boundaries(self):
        self.assertEqual([wait_ticks(x) for x in (0, 120.9, 150, 150.01, 179.1, 250, 250.1)],
                         [1, 3, 3, 4, 4, 5, 6])

    def test_quadratic(self):
        self.assertAlmostEqual(jerk_rms([(t, 3*t*t, 0) for t in range(8)]), 0)

    def test_cubic_vector_norm(self):
        t = [i * 0.05 for i in range(12)]
        self.assertAlmostEqual(jerk_rms([(3*x**3, 4*x**3, 0) for x in t]), 30.0)

    def test_no_unmatched_tail(self):
        runs = {key: [(0, 0, 0)] * 5 for key in "ABCDE"}
        runs["D"].append((1, 2, 3))
        self.assertGreater(jerk_rms(runs["D"]), 0)
        self.assertEqual(set(matched_jerks(runs).values()), {0.0})

    def test_mcnemar_and_holm(self):
        raw = [mcnemar_exact(*x) for x in [(0, 1), (1, 2), (1, 1), (0, 6)]]
        self.assertEqual(raw, [1, 1, 1, 0.03125])
        self.assertEqual(holm(raw), [1, 1, 1, 0.125])
        self.assertEqual(mcnemar_exact(0, 0), 1)

    def test_bad_input(self):
        for fn, arg in [(wait_ticks, -1), (jerk_rms, [(0, 0, 0)] * 3),
                        (jerk_rms, [(0, 0, float("nan"))] * 4),
                        (matched_jerks, {}), (holm, [1.2])]:
            with self.assertRaises(ValueError):
                fn(arg)


if __name__ == "__main__":
    unittest.main()
