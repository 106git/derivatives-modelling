# Verification

The suite ran on Windows with Python 3.12.10 in a new virtual environment. Direct dependency versions are in `requirements.txt`. Both the test suite and notebook verifier run locally without fetching data.

- **11 unit tests.** The standard at-the-money call and put reference values are 10.4505835722 and 5.5735260223. A separate normal-density payoff quadrature, split at the payoff kink, matched both prices for a dividend-paying contract with a negative rate to 11 decimal places.
- **Bounds and edge cases.** Put–call parity and discounted bounds were checked on 140 contracts spanning short maturity and extreme strikes and volatility. Expiry and the deterministic limit were checked independently. An extreme-volatility roundoff case now snaps to the analytical upper bound.
- **Sensitivities and inversion.** All five analytical Greeks match central differences for calls and puts. Brent and safeguarded Newton agree on representable model prices. The notebook measured a worst absolute volatility error of about `2.4e-14` on its round-trip grid. Changes from adding one tick are much larger in the wings.
- **Tree and simulation.** A direct binomial sum independently matched the European backward recurrence. At 800 steps the American at-the-money put was about 6.089402, and the dividend-free call satisfied the expected exercise relation under positive rates. Seeded Monte Carlo agreed with the closed-form comparator within its test tolerance and improved standard error with antithetic sampling at the same payoff budget.
- **Notebook execution.** Six notebooks ran end-to-end in separate kernels and each rendered one figure. The volatility surface checked bounds, discrete strike monotonicity, convexity, calendar monotonicity and log-moneyness symmetry. Published notebooks retain verified PNG figures and selected standard output. Fresh executed copies and kernel artefacts are excluded from Git.

The tests cover well-scaled contracts plus explicit stress cases. They do not establish accuracy for arbitrary floating-point magnitudes or live market calibration.
