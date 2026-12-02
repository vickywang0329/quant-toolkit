# quant-toolkit

Small, tested building blocks I use for return statistics, volatility, PCA and option pricing.

I kept rewriting the same few functions every time I analysed a market or checked a model: fitting a fat-tailed distribution, counting how often "impossible" moves actually happen, estimating tomorrow's volatility without peeking at tomorrow, and backing implied volatility out of an option price. This repo is where those functions live now, each with tests that pin down the behaviour I rely on.

My stock dashboard imports this package for its market volatility page, so the numbers there come from the same tested code.

## What's inside

| Module | What it does |
|---|---|
| `returns` | Log and simple returns from a price series, with basic data checks |
| `distribution` | Moments, Jarque-Bera (split into its skew and kurtosis parts), normal vs Student t fits by maximum likelihood with AIC, k-sigma event counts, QQ plot points |
| `volatility` | EWMA (RiskMetrics) volatility with no look-ahead, decay of a volatility shock, next-day price ranges, downside probabilities under normal, Student t and filtered historical simulation |
| `pca` | Positive-definiteness check, repairing an invalid correlation matrix, PCA with explained variance |
| `pricing` | Black-Scholes price and Greeks, central-difference derivatives, an implied volatility solver that still converges on deep out-of-the-money options |

## Install

```bash
pip install git+https://github.com/vickywang0329/quant-toolkit.git
```

For development:

```bash
git clone https://github.com/vickywang0329/quant-toolkit.git
cd quant-toolkit
pip install -e ".[dev]"
pytest
```

## Quick start

```python
import pandas as pd
from quant_toolkit import distribution, returns, volatility

prices = pd.read_csv("prices.csv", parse_dates=["date"]).set_index("date")["close"]
r = returns.log_returns(prices)

print(distribution.jarque_bera(r))
print(distribution.sigma_event_table(r))           # observed vs expected 3/4/5/6-sigma days

ew = volatility.ewma_variance(r)                   # sigma_t only uses returns up to t-1
sigma = ew.attrs["next_sigma"]                     # forecast for the next trading day
print(volatility.move_ranges(prices.iloc[-1], sigma))
print(volatility.downside_probabilities(sigma, ew["z"]))
```

```python
from quant_toolkit.pricing import bs_price, implied_vol

price = bs_price(S=100, K=160, T=0.25, r=0.02, sigma=0.35)
implied_vol(price, S=100, K=160, T=0.25, r=0.02)   # 0.35, even this far out of the money
```

## Example: the Taiwan stock market, 1997–2026

`examples/return_report.py` runs the whole distribution and volatility check on any CSV of daily closes. I ran it on the TAIEX from July 1997 to November 2026 (7,198 daily returns). The data isn't included here.

**Daily returns are clearly not normal.** Excess kurtosis is 4.3, and almost all of the Jarque-Bera statistic (5,502 out of 5,595) comes from the kurtosis part, not the skew.

**A normal distribution badly underestimates big days.** Measured against the full-sample standard deviation:

| Move larger than | Observed | Expected if normal | Expected under fitted t |
|---|---|---|---|
| 3 sigma | 118 | 19 | 135 |
| 4 sigma | 35 | 0.46 | 61 |
| 5 sigma | 7 | 0.004 | 32 |
| 6 sigma | 5 | 0.00001 | 19 |

The normal model says a 4-sigma day should come about once every 63 years; it happened 35 times. The fitted Student t (about 3 degrees of freedom) fits the body much better (AIC lower by about 1,270) but overshoots beyond 5 sigma. The TAIEX had a 7% daily price limit until mid-2015 and 10% after that, which clips the extreme tail.

**About 40% of the fat tail is volatility clustering.** Re-measuring each day with its EWMA volatility (built only from earlier days) cuts the 4-sigma count from 35 to 21. What is left are mostly shocks that arrive out of a calm market, before the EWMA has had a chance to react.

![QQ plots](examples/output/qq.png)

![EWMA volatility](examples/output/ewma_vol.png)

## Design decisions

- **No look-ahead in volatility.** `ewma_variance` returns, for each day, the forecast that was available before that day started. A test shocks one day's return and checks that the same day's sigma doesn't move.
- **Implied volatility never jumps out of bounds.** Newton's method is fast but fails on deep out-of-the-money options, where vega is close to zero and one step can land at several thousand percent. Every Newton step that would leave the current bisection bracket is replaced with a bisection step.
- **Fat tails are reported two ways.** The Student t and the filtered historical simulation usually disagree in the far tail, and I'd rather see both than pretend one is right.

## Tests

```bash
pytest
```

The tests check put-call parity, Greeks against finite differences, implied volatility round trips (including strikes where plain Newton fails), Jarque-Bera on normal vs fat-tailed samples, the EWMA recursion and its no-look-ahead property, and PCA against a covariance matrix I worked out by hand.

## License

MIT
