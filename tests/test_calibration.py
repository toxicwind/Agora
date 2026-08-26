import unittest

from agora import (
    CalibratorBank,
    HistogramCalibrator,
    IdentityCalibrator,
    OnlineLogitCalibrator,
    TaskUnit,
)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.unit = TaskUnit("u", "Solve the unit")

    def test_histogram_uses_supplied_bins(self):
        calibrator = HistogramCalibrator([0.5, 1.0], [0.3, 0.8])
        self.assertEqual(calibrator.calibrate("a", self.unit, 0.4), 0.3)
        self.assertEqual(calibrator.calibrate("a", self.unit, 0.9), 0.8)

    def test_online_feedback_changes_parameters(self):
        calibrator = OnlineLogitCalibrator(IdentityCalibrator(), learning_rate=0.1)
        before = calibrator.parameters_for("a")
        calibrator.update("a", self.unit, 0.8, False)
        self.assertNotEqual(calibrator.parameters_for("a"), before)

    def test_calibrator_bank_routes_by_agent(self):
        bank = CalibratorBank(
            {"a": HistogramCalibrator([1.0], [0.25])},
            fallback=IdentityCalibrator(),
        )
        self.assertEqual(bank.calibrate("a", self.unit, 0.8), 0.25)
        self.assertEqual(bank.calibrate("b", self.unit, 0.8), 0.8)

    def test_online_calibrator_rejects_invalid_epsilon(self):
        with self.assertRaisesRegex(ValueError, "epsilon"):
            OnlineLogitCalibrator(IdentityCalibrator(), epsilon=0.0)


if __name__ == "__main__":
    unittest.main()
