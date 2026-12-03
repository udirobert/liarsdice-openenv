import unittest

import numpy as np
from liarsdice_openenv.evaluation.exact import exact_evaluate, strategy_shape


class ExactEvaluatorTest(unittest.TestCase):
    def test_uniform_2d3f_matches_supplementary_regression(self):
        result = exact_evaluate(faces=3)
        self.assertAlmostEqual(result["ev_player0"], 0.00925925925925926, places=12)
        self.assertAlmostEqual(
            result["exploitability_player0"], 0.7411578552525054, places=12
        )
        self.assertAlmostEqual(
            result["exploitability_player1"], 0.7368340098021168, places=12
        )

    def test_explicit_zero_table_matches_uniform_null_table(self):
        rows, cols = strategy_shape(3)
        zeros = np.zeros((rows, cols), dtype=np.float64)
        explicit = exact_evaluate(zeros, zeros, faces=3)
        implicit = exact_evaluate(faces=3)
        self.assertAlmostEqual(
            explicit["exact_exploitability"],
            implicit["exact_exploitability"],
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
