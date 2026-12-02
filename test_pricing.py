import math
import unittest

from scipy.integrate import quad

from pricing import binomial, black_scholes as bs, bounds, greeks, implied_volatility, monte_carlo


class PricingTests(unittest.TestCase):
    def test_classic_reference_values(self):
        self.assertAlmostEqual(bs(100, 100, 1, .05, .20), 10.450583572185565, places=11)
        self.assertAlmostEqual(bs(100, 100, 1, .05, .20, right="put"), 5.573526022256971, places=11)

    def test_independent_terminal_quadrature(self):
        s, k, t, r, vol, q = 104, 111, .65, -.01, .32, .025
        drift = (r - q - vol**2 / 2) * t
        scale = vol * math.sqrt(t)
        kink = (math.log(k / s) - drift) / scale
        for right, sign, interval in (("call", 1, (kink, 12)), ("put", -1, (-12, kink))):
            def integrand(z):
                st = s * math.exp(drift + scale * z)
                return sign * (st - k) * math.exp(-z*z/2) / math.sqrt(2*math.pi)
            reference = math.exp(-r*t) * quad(integrand, *interval, epsabs=1e-11)[0]
            self.assertAlmostEqual(bs(s, k, t, r, vol, q, right), reference, places=11)

    def test_parity_and_bounds_under_stress(self):
        for k in (1e-4, 50, 99.999, 100, 101, 200, 1e6):
            for t in (1e-10, .01, 1.0, 10.0):
                for vol in (1e-6, .01, .2, 2, 8):
                    c = bs(100, k, t, -.03, vol, .04)
                    p = bs(100, k, t, -.03, vol, .04, "put")
                    self.assertAlmostEqual(c-p, 100*math.exp(-.04*t)-k*math.exp(.03*t), delta=3e-10)
                    for right, value in (("call", c), ("put", p)):
                        lo, hi = bounds(100, k, t, -.03, .04, right)
                        self.assertGreaterEqual(value, lo)
                        self.assertLessEqual(value, hi + 1e-9)

    def test_roundoff_respects_extreme_upper_bound(self):
        self.assertEqual(bs(.1, .2, 1, 0, 100), .1)
        self.assertEqual(bs(.2, .1, 1, 0, 100, right="put"), .1)
        with self.assertRaises(ValueError):
            bs(100, 100, 10, -1000, .20)

    def test_expiry_and_zero_variance(self):
        self.assertEqual(bs(87, 100, 0, .05, .20, right="put"), 13)
        self.assertEqual(bounds(110, 100, 0, .05), (10, 10))
        self.assertAlmostEqual(bs(100, 99, 2, .05, 0, .02),
                               100*math.exp(-.04)-99*math.exp(-.10))
        self.assertLess(bs(100, 100, 1e-10, 0, .20), .001)
        with self.assertRaises(ValueError):
            greeks(100, 100, 0, .05, .20)
        with self.assertRaises(ValueError):
            bs(0, 100, 1, .05, .2)

    def test_greeks_independent_central_differences(self):
        s, k, t, r, vol, q = 103, 110, .8, .06, .27, .03
        for right in ("call", "put"):
            def value(spot=s, time=t, rate=r, sigma=vol):
                return bs(spot, k, time, rate, sigma, q, right)
            analytical = greeks(s, k, t, r, vol, q, right)
            h = 1e-4
            d = .01
            numeric = {
                "delta": (value(spot=s+d)-value(spot=s-d))/(2*d),
                "gamma": (value(spot=s+d)-2*value()+value(spot=s-d))/d**2,
                "vega": (value(sigma=vol+h)-value(sigma=vol-h))/(2*h),
                "theta": (value(time=t-h)-value(time=t+h))/(2*h),
                "rho": (value(rate=r+h)-value(rate=r-h))/(2*h),
            }
            for key, calculated in numeric.items():
                self.assertAlmostEqual(analytical[key], calculated, delta=4e-6, msg=key)

    def test_implied_vol_round_trip(self):
        for method in ("newton", "brent"):
            for k, t, vol in ((100, .001, .02), (120, .3, .4), (80, 2., .12), (300, .8, 2.5),
                              (180, .1, .23)):
                for right in ("call", "put"):
                    price = bs(100, k, t, .03, vol, .01, right)
                    lower, _ = bounds(100, k, t, .03, .01, right)
                    # ITM rounding can remove all observable time value.
                    if price == lower:
                        continue
                    result = implied_volatility(price, 100, k, t, .03, .01, right, method=method)
                    self.assertAlmostEqual(result.volatility, vol, delta=2e-9)
                    self.assertLess(abs(result.residual), 2e-9)

    def test_inversion_domain_and_bracket_cap(self):
        lo, hi = bounds(110, 100, 1, .03)
        self.assertEqual(implied_volatility(lo, 110, 100, 1, .03).volatility, 0)
        for price in (-1, lo-.01, hi, hi+.01, math.nan):
            with self.assertRaises(ValueError):
                implied_volatility(price, 110, 100, 1, .03)
        with self.assertRaises(ValueError):
            implied_volatility(bs(100, 100, 1, .03, 1), 100, 100, 1, .03, max_vol=.3)
        with self.assertRaises(ValueError):
            implied_volatility(0, 100, 100, 0, .03)

    def test_tree_against_independent_binomial_sum(self):
        s,k,t,r,v,q,n = 112, 120, .7, .03, .21, .01, 29
        d = t / n
        u = math.exp(v*math.sqrt(d))
        p = (math.exp((r-q)*d)-1/u)/(u-1/u)
        reference = math.exp(-r*t) * sum(
            math.comb(n,j)*p**j*(1-p)**(n-j)*max(k-s*u**(2*j-n),0)
            for j in range(n+1))
        self.assertAlmostEqual(binomial(s,k,t,r,v,q,"put",steps=n), reference, places=11)

    def test_tree_limit_and_early_exercise(self):
        x = (100, 100, 1, .05, .20)
        for right in ("call", "put"):
            european = binomial(*x, right=right, steps=800)
            american = binomial(*x, right=right, steps=800, american=True)
            self.assertAlmostEqual(european, bs(*x, right=right), delta=.004)
            if right == "call":
                self.assertAlmostEqual(american, european, places=10)
            else:
                self.assertGreater(american-european, .4)
        with self.assertRaises(ValueError):
            binomial(100, 100, 1, .4, .01, steps=1)

    def test_monte_carlo_precision_and_deterministic_limit(self):
        x = (100, 100, 1, .05, .20)
        naive = monte_carlo(*x, samples=60_000, seed=8)
        paired = monte_carlo(*x, samples=30_000, seed=8, antithetic=True)
        self.assertLess(paired[1], naive[1])  # same number of payoff evaluations
        self.assertLess(abs(paired[0]-bs(*x)), 4*paired[1])
        zero = monte_carlo(80, 90, 0, .05, .2, right="put", samples=100)
        self.assertEqual(zero, (10.0, 0.0))


if __name__ == "__main__":
    unittest.main()
