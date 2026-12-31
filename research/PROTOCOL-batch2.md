# Batch 2: six signals from the community sweep

**Committed before any batch 1 or batch 2 result was read.** Same data, universe, samples, entry, label and estimator as [`PROTOCOL.md`](PROTOCOL.md). The only change is the hurdle: 24 tests now, so PASS needs abs(t) at least **2.9** (one-sided 5% / 24 = 2.87, rounded up). WEAK stays at 2.0.

Ranks are against announcements in the prior 91 calendar days, scaled to [-0.5, 0.5].

| id | Hypothesis | Primary coefficient (Fama-MacBeth by quarter) | Sign | Source |
|---|---|---|---|---|
| S1_LATE_HOLD | SUE pays after day 5, not inside it | SUE rank on the beta-adjusted return from the open of d+7 to the close of d+21 | positive | [lukelipinski backtest](https://github.com/lukelipinski/earnings-momentum-backtester), [guptagaurav-info](https://github.com/guptagaurav-info/earnings-drift-out-of-sample) |
| S2_RUN_FADE | Past winners fade right after earnings | rank of RUN = 252-to-6-day return minus SPY, on y5, controlling for SUE rank and EAR rank | negative | [Limited attention and past stock market winners](https://ideas.repec.org/a/spr/reaccs/v15y2010i2d10.1007_s11142-009-9104-9.html) |
| S3_NEAR_HIGH | Good news drifts more near the 52-week high | SUE rank x NEAR rank on y20, both main effects included; NEAR = close[d-1] / max close over the previous 252 sessions | positive | [George, Hwang and Li](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2391455) |
| S4_PREV_REVERSAL | Last quarter's best reactors do worse this quarter | rank of the previous announcement's EAR on y10, controlling for SUE rank | negative | [Milian 2015](https://econpapers.repec.org/RePEc:bla:joares:v:53:y:2015:i:1:p:175-220), [Quantpedia](https://quantpedia.com/strategies/reversal-in-post-earnings-announcement-drift) |
| S5_CROWDED_DAY | Drift is stronger when many firms report at once | SUE rank x NRANK on y20, both main effects included; NRANK = rank of the number of dataset firms announcing on that session | positive | [Investor distraction, SSRN 980958](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=980958) |
| S6_OVERNIGHT | The drift arrives overnight, not intraday | SUE rank on (overnight minus intraday return, each minus SPY's) summed over sessions d+2 to d+6 | positive | [Lou, Polk and Skouras](https://personal.lse.ac.uk/polk/research/TugOfWar.pdf) |

S2 and S3 predict opposite things for stocks that have already run up, and N04 in batch 1 is the mirror image of S4. That is deliberate: the data should settle it, and at most one side can win.
