# DP regression for small data

## Goal

How well do Dirichlet process (DP) regression models learn the relationship between x and y with **small data (n ≈ 20–500)**, and how **well calibrated are their predictive intervals**, compared with Gaussian processes (GPs), tree methods and simple baselines?

The main evaluation criterion is uncertainty. With small n, point accuracy is often similar across methods; the interesting differences are in whether the intervals are honest.

### What DP regression should offer

A DP mixture regression estimates the whole conditional distribution **p(y | x)**, not just E[y | x]. That distribution can be:
- heteroscedastic (each expert has its own σ_h)
- skewed or heavy-tailed
- multimodal (two plausible values of y at the same x)
- discontinuous (sharp changes in regime)

Expected result: DP models win when the noise structure is complicated, and tie or lose on smooth functions with simple noise. The open question is whether their priors are strong enough at small n, since they have many more parameters than a GP.

## The two DP models

Both use K truncated components with simple linear-regression experts:

```
expert h:  y | x, z=h ~ N(c_h + xᵀβ_h, σ_h²)
```

Both learn cluster membership from (x, y) during training and **predict from x alone**:
`p(y* | x*) = Σ_h p(z=h | x*) · N(y* | c_h + x*ᵀβ_h, σ_h²)`

### 1. Logistic stick-breaking mixture of experts ([Ren et al., 2011](https://jmlr.org/papers/v12/ren11a.html))

Discriminative: the gate is a regression on x.

```
V_h(x) = sigmoid(a_h + xᵀb_h),   h = 1..K-1;   V_K = 1
w_h(x) = V_h(x) · ∏_{k<h} (1 − V_k(x))
```

- Training likelihood: `logsumexp_h [ log w_h(x_i) + log N(y_i | …) ]`
- Prediction: `p(z=h | x*) = w_h(x*)`
- Geometry: acts like a decision list. Stick 1's boundary is one straight line across the whole space; each later stick splits what's left over.
- Doesn't model p(x), so it has no built-in sense of where the training data are.

### 2. Joint DP mixture / DP-GLM ([Hannah, Blei & Powell, 2011](https://jmlr.org/papers/v12/hannah11a.html); see also [Müller, Erkanli & West, 1996](http://www2.stat.duke.edu/~mw/MWextrapubs/Mueller1996.pdf); [Shahbaba & Neal, 2009](https://jmlr.org/papers/v10/shahbaba09a.html))

Generative: ordinary stick-breaking weights, and each cluster also has a distribution over x.

```
w ~ StickBreaking(α)  (Beta(1, α) sticks, truncated at K; no x dependence)
x | z=h ~ N(μ_h, Σ_h)
y | x, z=h ~ N(c_h + xᵀβ_h, σ_h²)
```

- Training likelihood: `logsumexp_h [ log w_h + log N(x_i | μ_h, Σ_h) + log N(y_i | …) ]`
- Prediction: `p(z=h | x*) ∝ w_h · N(x* | μ_h, Σ_h)` (the gate is implied by Bayes' rule)
- Geometry: Gaussian blobs in x (quadratic boundaries).
- Pros: a simple prior, and it models where the data are, so intervals should widen naturally in sparse regions and when extrapolating. It also handles missing x.
- Cons: you need a distribution for x (mixed or categorical x needs suitable distributions). When x has many dimensions, the p(x) term outweighs p(y | x) in the clustering; enriched DPs fix this ([Wade et al., 2014](https://jmlr.org/papers/v15/wade14a.html)). Expected to matter little with low-dimensional x.

## Comparison models

| Family | Model | Why include it |
|---|---|---|
| GP | Standard GP (RBF / Matérn kernel, Gaussian noise) | Strong default for small data |
| GP | Heteroscedastic GP, or GP with Student-t noise | A fair opponent on datasets with varying noise |
| Trees | BART ([stochtree](https://github.com/StochasticTree/stochtree) or pymc-bart) | Bayesian trees with built-in posterior intervals |
| Trees | Gradient boosted trees with quantile loss, or NGBoost | The practical frequentist option |
| Trees | Gradient boosted trees with conformal prediction (CV+ / jackknife+, e.g. MAPIE) | Guaranteed average coverage; CV+ rather than split conformal, to avoid giving up data at small n |
| Baseline | Bayesian linear regression or spline model | "Is any of this worth it?" |
| Baseline (optional) | TabPFN ([Hollmann et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)) | Pretrained model for small tabular data that outputs predictive distributions; very strong in this regime |

## Datasets

### Synthetic (each aimed at one behaviour)

| Dataset | What it tests | Expected to favour |
|---|---|---|
| Smooth function, constant noise | Basic function learning | GP |
| Piecewise linear with jumps | Regime changes | Stick-breaking, BART |
| Smooth function, noise grows with x | Heteroscedasticity | DP models, heteroscedastic GP |
| Two branches (y \| x bimodal) | Multimodal conditionals | DP models only |
| Uneven x density with gaps | Intervals in sparse regions and when extrapolating | DP-GLM, GP |

### Real (small)

- **mcycle** (motorcycle crash data, n = 133): strongly heteroscedastic with sharp changes. Available through `statsmodels.datasets.get_rdataset("mcycle", "MASS")`.
- **Old Faithful**: bimodal.
- Standard small regression benchmarks from the UCI repository (concrete, yacht, energy, etc.), which have published results to compare against.

### Protocol

- Learning curves: n ∈ {20, 50, 100, 200, 500}, with repeated random train/test splits at each n.
- Standardize x and y using the training data only.

## Metrics

| Aspect | Metric |
|---|---|
| Accuracy | RMSE |
| Probabilistic | Log predictive density on held-out data, CRPS |
| Calibration | Coverage of 50% / 80% / 95% intervals; PIT histograms |
| Sharpness | Average interval width (always reported alongside coverage) |
| Cost | Fit time |

## Implementation notes (NumPyro)

- Truncate at K (e.g. 10–20). Sum out the cluster labels with `logsumexp`, since NUTS can't sample discrete labels.
- Both DP models share the same expert code; only the gate / p(z | x) term differs.
- Use `log_sigmoid` for stable stick log-probabilities.
- Priors matter at small n: use a Gamma prior on α, weakly informative priors on β_h and σ_h on the standardized scale, and shrinkage on the stick-breaking gate slopes b_h.
- Expect label switching. Evaluate only quantities that don't depend on labels (predictive densities, intervals, co-clustering).
- Predictive intervals: draw posterior samples → for each, sample y* from the mixture at x* → take empirical quantiles.

## Out of scope (for now)

Other DP variants, considered and set aside: probit stick-breaking (behaves like logistic under NUTS), kernel stick-breaking, product partition models with covariates (PPMx), enriched DPs, tree-structured gates, and a softmax-gated finite mixture of experts. Background in the [Rodríguez & Dunson (2011)](https://projecteuclid.org/journals/bayesian-analysis/volume-6/issue-1/Nonparametric-Bayesian-models-through-probit-stick-breaking-processes/10.1214/11-BA605.full), [Dunson & Park (2008)](https://people.eecs.berkeley.edu/~jordan/sail/readings/dunson-park.pdf) and [Müller, Quintana & Rosner (2011)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3090756) papers.

## Next steps

1. Clean up the logistic stick-breaking model in `scratch.ipynb`. Factor the shared expert code and posterior-predictive sampling into functions.
2. Implement the DP-GLM using the same expert code.
3. Build the synthetic datasets and the evaluation harness (metrics + learning curves).
4. Add the comparison models: GP and BART first, then gradient boosting / conformal, then the baselines.
5. Run on mcycle as the first real-data check.
