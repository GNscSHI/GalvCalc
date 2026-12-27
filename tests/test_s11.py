"""Independent checks of the Fig. 4a inputs and Fig. S11 endpoints."""
import unittest
import numpy as np
from GalvCalc.paper_figures.reproduce_s11 import balance, cases, sweep


class PartitionTest(unittest.TestCase):
    def test_la(self):
        case = cases()["Mg-1La"]
        np.testing.assert_allclose(case[4], [.495612, .457488, .0469])
        e, i = balance(case, .52)
        self.assertAlmostEqual(e, -1.649855, places=6)
        self.assertAlmostEqual(i*1e6, 16.62184, places=4)

    def test_sweep(self):
        inputs = cases()
        for name, expected in [("Mg", .23/1.33), ("Mg-3Nd", .472154),
                               ("Mg-1La", .557062), ("Mg-5Y-0.5Nd", 1.)]:
            t = sweep(inputs[name])
            peak = t.loc[t.i_A_cm2.idxmax()]
            self.assertAlmostEqual(peak.matrix_anodic_fraction, expected, places=5)
            self.assertEqual(peak.shift_mV, 0.)
            self.assertEqual(peak.relative_current, 1.)
            self.assertTrue((t.relative_current > 0).all())
            self.assertTrue(np.isfinite(t.to_numpy()).all())
