# Held-out linear state-transition skill

Canonical name `flowPredictability`; metricVersion **1.0.0**, result schema **1**; method status **proposed**.

Fit direct-horizon ridge maps z(t+h)=A*z(t)+b. An intercept is unpenalized, feature scaling is learned on training rows, and ridge strength is selected in inner whole-trial folds. Horizons must be integer multiples of physical bin width. No pair crosses a trial boundary or missing segment. Loss weights give each trial equal total weight. Return curves for all prespecified horizons; the first requested horizon is the primary, never the best observed horizon.

Baselines on the same target rows are training mean, persistence z(t), and training-only exact-time task template. SkillPersistence=1-SSE_model/SSE_persistence; zero baseline error is undefined and negative skill is retained. Coefficients, training IDs, folds, target/predicted rows, weighted sums and failures are retained. Weighted counts are explicitly distinguished from integer point counts.

Default retrospectiveTransition with conditionalOnSuppliedEmbedding uses existing states, which may use future observations. It is not online prediction. FullyCrossValidated refits the neural representation inside every fold, at a prespecified fixed Dimension. causalForecast requires raw counts plus fullyCrossValidated: each feature state uses only the observation prefix ending at its origin; target states use the prefix ending at target time. Even symmetric PCA smoothing is truncated and boundary-normalized within the prefix. The first bin is unavailable. Future-corruption tests cover both adapters and the complete PCA forecasting workflow.

Only direct-horizon ridge and PCA/FA/RBF-GPFA representations are supported. This code does not tune embedding Dimension in the transition inner loop; prespecify it independently. GPFA prefix inference is exact but repeated prefix inversion is costly (roughly quartic in trial length across origins). No unconditional score invariances are promised.

## API and reproducibility

```matlab
result = metrics.evaluate(in,'flowPredictability','HorizonsSeconds',[.02 .04],'Mode','retrospectiveTransition');
```

Input is time-by-dimension trial cells with physical seconds and explicit identities; use `metrics.input`, `metrics.fromEmbedding`, or `NE.metricInput`. Inspect all resolved defaults with `metrics.registry('flowPredictability')`. Full results include counts, masks/support, coordinate policy, fit/source hashes and warnings, even when the primary is undefined. `valid` is a numerical/assumption status, not proof of biological validity.

Shared window, missingness, quantile, normalization and cache conventions: [README](README.md). Tests: `testTransitionAndBoundary, testCausalRefittedFlow, testFutureCorruption`. References: R2 principle; specification 6.1 operational definition; see [references](REFERENCES.md). No published implementation parity is asserted unless the implementation report explicitly records it.
