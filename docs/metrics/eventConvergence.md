# Prespecified event-window dispersion contraction

Canonical name `eventConvergence`; metricVersion **1.0.0**, result schema **1**; method status **proposed**.

Compute the duplicate-aware raw dispersion curve on one complete population and common time grid. The contrast is mean_pre(log D(t)) - mean_event(log D(t)), using separate, increasing, nonoverlapping prespecified physical windows. Positive values mean less dispersion in the event window; negative values mean expansion. This is neither stability of a dynamical attractor nor a Lyapunov exponent.

Both windows must have complete support from the same trials. Zero dispersion makes the default logarithmic contrast undefined. No numerical floor is silently added. A positive DispersionFloor is available only with explicit FloorRationale (including scale/units), and the fraction censored is returned. Raw curves and the full underlying dispersion result remain available. The units are a dimensionless log ratio.

Any positive constant radius normalizer cancels from the no-floor contrast. Consequently the no-floor statistic is invariant to common translation, orthogonal rotation and uniform amplitude scaling. A floor or changed physical windows can break that invariance. The common radius convention must not be used to conceal zero dispersion. Missing support and undefined windows return typed non-success status with counts.

No new representation is fitted. Computational cost is the dispersion calculation. Analytic contracting, stationary and expanding fixtures characterize the sign and scale. No general attractor or causal claim follows. Pseudo-event/event-jitter controls are not automatically generated here; define eligible event windows and exchangeability before adding that optional control.

## API and reproducibility

```matlab
result = metrics.evaluate(in,'eventConvergence','PreWindow',[-.8 -.4],'EventWindow',[.2 .6]);
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('eventConvergence')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testConvergence; characterize_metrics contraction fixtures`. References: Specification 6.3; not attributed to GPFA paper; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.
