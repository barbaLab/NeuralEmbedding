# References and implementation provenance

Bibliography reproduced from the user-supplied specification; it does not establish software parity. No new external estimator code is incorporated. Existing vendored GPFA source retains its notices; no licence is invented for this private repository. No optional dependency revision is pinned because P2 backends remain disabled.

### Research and official method documentation

**[R1] Yu, B. M., Cunningham, J. P., Santhanam, G., Ryu, S. I., Shenoy, K. V. & Sahani, M. (2009).** Gaussian-Process Factor Analysis for Low-Dimensional Single-Trial Analysis of Neural Population Activity. *Journal of Neurophysiology*, 102, 614-635. DOI: [10.1152/jn.90941.2008](https://doi.org/10.1152/jn.90941.2008). [Publisher full text](https://journals.physiology.org/doi/full/10.1152/jn.90941.2008).

Use for the GPFA observation model, latent-coordinate interpretation and leave-neuron-out validation. Do not attribute the new convergence contrast or all framework-specific defaults to this paper.

**[R2] Pei, F., Ye, J. et al. (2021).** Neural Latents Benchmark '21: Evaluating latent variable models of neural population activity. *NeurIPS Datasets and Benchmarks*. [Paper](https://arxiv.org/abs/2109.04463). [Official project and code entry point](https://neurallatents.github.io/).

Use for the principle of evaluating neural latent models using distinct predictive tasks. Framework-specific Gaussian scores, task-epoch decoding and ridge transition models here are not claimed to reproduce the entire NLB evaluation suite.

**[R3] Russo, A. A. et al. (2018).** Motor Cortex Embeds Muscle-like Commands in an Untangled Population Response. *Neuron*, 97, 953-966.e8. DOI: [10.1016/j.neuron.2018.01.004](https://doi.org/10.1016/j.neuron.2018.01.004). [Publisher article](https://www.sciencedirect.com/science/article/pii/S0896627318300072).

Use for trajectory tangling and its context-dependent interpretation. The specified cross-trial masks, epsilon reference and session aggregation are explicitly an adaptation; exact replication of the paper's implementation requires an additional source/code parity check.

**[R4] Elsayed, G. F., Lara, A. H., Kaufman, M. T., Churchland, M. M. & Cunningham, J. P. (2016).** Reorganization between preparatory and movement population responses in motor cortex. *Nature Communications*, 7, 13239. DOI: [10.1038/ncomms13239](https://doi.org/10.1038/ncomms13239). [Article](https://www.nature.com/articles/ncomms13239).

Use for neural subspace comparisons and covariance-weighted alignment. The principal-angle overlap in this specification has its own definition and must not be mislabeled as the paper's alignment index.

**[R5] Gallego, J. A., Perich, M. G., Chowdhury, R. H., Solla, S. A. & Miller, L. E. (2020).** Long-term stability of cortical population dynamics underlying consistent behavior. *Nature Neuroscience*, 23, 260-270. DOI: [10.1038/s41593-019-0555-4](https://doi.org/10.1038/s41593-019-0555-4). [Article](https://www.nature.com/articles/s41593-019-0555-4).

Use for the distinction between recording-level changes and aligned latent dynamics. Do not interpret a loading-subspace angle as identical to a cross-session latent-trajectory alignment analysis.

**[R6] Chun, C., Canatar, A., Chung, S. & Lee, D. (2026).** Estimating Dimensionality of Neural Representations from Finite Samples. *International Conference on Learning Representations*. [Official proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9768645621c2cd6c5b851a06205b92cf-Abstract-Conference.html). [Preprint](https://arxiv.org/abs/2509.26560). [Version 2 full text](https://arxiv.org/html/2509.26560v2).

Use for finite-sampling PR correction and its assumptions. Do not extrapolate its row/column sampling guarantees to arbitrary serial time bins or learned latent axes without justification.

**[R7] Chun and collaborators: official `dimensionality` implementation.** [Repository](https://github.com/badooki/dimensionality).

The reviewed README documents row/column/both-axis and finite-population variants, an internal centring requirement, optional repeated-measure noise correction and an MIT licence. Pin the actual adopted code revision; this handoff does not freeze or validate a particular release.

**[R8] Venna, J. & Kaski, S. (2001).** Neighborhood Preservation in Nonlinear Projection Methods: An Experimental Study. *ICANN*, 485-491. Formula, parameter constraints and reference citation available in the [official scikit-learn trustworthiness documentation](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html).

Use the pinned implementation for unrestricted numerical parity. The variable-candidate masked formula in section 7.1 is a separately specified adaptation, not an undocumented call to the standard function.

**[R9] Ostrow, M., Eisen, A., Kozachkov, L. & Fiete, I. (2023).** Beyond Geometry: Comparing the Temporal Structure of Computation in Neural Circuits with Dynamical Similarity Analysis. *Advances in Neural Information Processing Systems*, 36. [Official proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6ac807c9b296964409b277369e55621a-Abstract-Conference.html). DOI: [10.52202/075280-1467](https://doi.org/10.52202/075280-1467).

Use for an optional genuine DSA adapter. No DSA implementation or algorithmic parity is claimed in this document.

