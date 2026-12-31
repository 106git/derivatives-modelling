import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from market_chain import calibrate_chain, load_chain_csv, main
from pricing import black_scholes

SAMPLE_CSV = Path(__file__).resolve().parent / "data" / "sample_option_chain.csv"


class MarketChainTests(unittest.TestCase):
    def test_sample_chain_filters_anomalies_and_inverts_iv(self):
        quotes = load_chain_csv(SAMPLE_CSV)
        result = calibrate_chain(quotes)

        self.assertEqual(len(result.calibrated), 10)
        self.assertEqual(len(result.rejected), 3)
        reasons = {item.reason for item in result.rejected}
        self.assertEqual(reasons, {
            "crossed_quote",
            "wide_spread",
            "outside_no_arbitrage_bounds",
        })

        for item in result.calibrated:
            q = item.quote
            reprice = black_scholes(
                q.spot, q.strike, q.maturity, q.rate, item.implied_vol, q.dividend, q.right
            )
            self.assertAlmostEqual(reprice, item.mid, delta=1e-8)

    def test_sample_chain_exhibits_downward_equity_skew_and_tight_parity(self):
        quotes = load_chain_csv(SAMPLE_CSV)
        result = calibrate_chain(quotes)

        puts = sorted(
            (item for item in result.calibrated if item.quote.right == "put"),
            key=lambda item: item.quote.strike,
        )
        ivs = [item.implied_vol for item in puts]
        self.assertEqual(len(ivs), 5)
        self.assertGreater(ivs[0], ivs[-1])
        for higher, lower in zip(ivs, ivs[1:]):
            self.assertGreater(higher, lower)

        self.assertEqual(len(result.parity_checks), 5)
        for check in result.parity_checks:
            self.assertLess(abs(check.residual), 0.05)

    def test_cli_outputs_calibration_summary(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main([str(SAMPLE_CSV)])
        self.assertEqual(code, 0)
        output = buffer.getvalue()
        self.assertIn("Calibrated quotes: 10 | Rejected quotes: 3", output)
        self.assertIn("Put-Call Parity Checks", output)
        self.assertIn("outside_no_arbitrage_bounds", output)


if __name__ == "__main__":
    unittest.main()
