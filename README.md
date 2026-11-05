# NeuralEmbedding

Count-based PCA, FA and GPFA fitting, conditional inference and whole-trial nested validation.

See [VALIDATION.md](VALIDATION.md) for installation, the revised analysis contract, tests, interpretation and the R03 entry point.

Run `setupNeuralEmbedding` to add the library and the optional ignored `custom/` folder. Local R03 validation starts with `custom/buildNEobject_R03LesionStudy_revised.m`. Legacy embeddings must be refitted. See [CUSTOMIZATION.md](CUSTOMIZATION.md) for configuration and adapter ownership.

A saved full-data fit can be restored into an interactive object without refitting, and stored nested-CV records can be reported with [gramm](https://github.com/piermorel/gramm) (installed separately, figures only). See [docs/how-to/validation-workflow.md](docs/how-to/validation-workflow.md) and `examples/validation_report_workflow.m`.
# Versioned dynamics metrics

The revised metric API is documented in [docs/metrics/README.md](docs/metrics/README.md).
Use `metrics.evaluate(input,name,options)` or `NE.computeMetrics(name,options)`
for the versioned P0/P1 metrics. `examples/metrics_synthetic.m` demonstrates all
ten metrics; the local `custom/r03_metrics_config.m` template leaves scientific choices explicit.
Legacy helpers are archived in `deprecated/` and are excluded from active dispatch. See the implementation report for measured
validation, optional-backend status and limitations.

CCA/MCCA are archived outside the supported count-model API. See [MULTISET_STATUS.md](MULTISET_STATUS.md) for the deliberate boundary and the required multiset validation work.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the unified readers, explicit option factories and retained diagnostics. `examples/embedding_workflow.m` demonstrates the supported workflow. See [deprecated/README.md](deprecated/README.md) for API replacements.
