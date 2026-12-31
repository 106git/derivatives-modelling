# Derivatives modelling

Mathematical and numerical methods for derivative valuation, implied volatility and risk sensitivities.

| Notebook | Question |
| --- | --- |
| [Black–Scholes–Merton](black-scholes.ipynb) | How do discounted bounds and parity behave across strikes and near expiry? |
| [Option Greeks](option-greeks.ipynb) | Where do finite differences agree with analytical sensitivities, and where do they lose precision? |
| [Implied volatility](implied-volatility.ipynb) | How do bracketed solvers behave in the wings and under quote perturbations? |
| [Binomial trees](binomial-trees.ipynb) | How does a lattice converge, and where is early exercise valuable? |
| [Monte Carlo](monte-carlo.ipynb) | How does precision change with payoff evaluations and antithetic sampling? |
| [Volatility surface](volatility-surface.ipynb) | What smile and term structure emerge from a risk-neutral mixture? |

## External option-chain CSV calibration

[`market_chain.py`](market_chain.py) applies the pricing kernel in [`pricing.py`](pricing.py) to standard flat option-chain CSV exports (broker or exchange snapshot schema). It screens out real-world quote anomalies—crossed quotes (`bid > ask`), wide relative spreads, low open interest and prices outside European no-arbitrage bounds—then inverts implied volatilities, computes analytical Greeks and checks put-call parity across matched call/put strikes.

```sh
python -m market_chain data/sample_option_chain.csv
```

[`data/sample_option_chain.csv`](data/sample_option_chain.csv) is an offline market-format schema fixture containing both liquid call/put strike pairs and deliberate quote anomalies for reproducible testing. Any external CSV with the same columns (`symbol, quote_date, expiry, right, strike, spot, maturity, rate, dividend, bid, ask, volume, open_interest`) can be passed directly.

## Run

Use Python 3.12 in an isolated environment.

```sh
python -m venv .venv
# Activate the environment before continuing.
python -m pip install -r requirements.txt
python -m unittest -v
python verify_notebooks.py
python -m market_chain data/sample_option_chain.csv
```

Activate with `source .venv/bin/activate` on POSIX or `./.venv/Scripts/Activate.ps1` in PowerShell. Open the notebooks from the repository root in any Jupyter-compatible editor using that kernel. The published notebooks include the verified figures and selected numerical outputs. The verifier clears those outputs in memory, runs each notebook in a fresh kernel, and writes fresh results to the ignored `.executed` directory. Direct dependencies are pinned. See [verification](VERIFICATION.md) for the tested environment.

## Scope

Rates and continuous dividend yields are annual decimal values, maturities are in years, and prices are per underlying unit. Calendar theta is per year. Vega and rho are per unit. Pricing uses flat parameters on each contract. The tree permits early exercise but does not model discrete cash dividends. Monte Carlo uses exact lognormal terminal simulation. The volatility surface comes from a risk-neutral mixture, while `market_chain.py` demonstrates quote hygiene, IV inversion and parity verification on external CSV chain exports. Live broker connections and trading execution are outside the scope.

The binomial tree uses backward induction. The Black–Scholes kernel, Greeks, implied-volatility solvers, Monte Carlo comparison, volatility surface and CSV chain calibrator are standalone implementations. Dependencies retain their own licences. See [LICENSE](LICENSE) for evaluation and review terms.

## References

- [MIT OpenCourseWare, risk-neutral valuation](https://ocw.mit.edu/courses/18-642-topics-in-mathematics-with-applications-in-finance-fall-2024/mit18_642_f24_lec21.pdf)
- [SciPy Brent solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html)
