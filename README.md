# mixedlm

[![CI](https://github.com/Cameron-Lyons/mixedlm/actions/workflows/ci.yml/badge.svg)](https://github.com/Cameron-Lyons/mixedlm/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/mixedlm.svg)](https://pypi.org/project/mixedlm/)
[![Python](https://img.shields.io/pypi/pyversions/mixedlm.svg)](https://pypi.org/project/mixedlm/)
[![codecov](https://codecov.io/gh/Cameron-Lyons/mixedlm/branch/main/graph/badge.svg)](https://codecov.io/gh/Cameron-Lyons/mixedlm)
[![Docs](https://readthedocs.org/projects/mixedlm/badge/?version=latest)](https://mixedlm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

mixedlm fits mixed-effects models in Python with an API inspired by R's [lme4](https://github.com/lme4/lme4) package. It has a Rust backend for matrix factorizations and likelihood evaluations, and accepts both pandas and polars DataFrames.

**[Documentation](https://mixedlm.readthedocs.io/)** | **[PyPI](https://pypi.org/project/mixedlm/)** | **[Changelog](https://github.com/Cameron-Lyons/mixedlm/blob/main/CHANGELOG.md)**

## Features

<!-- --8<-- [start:features] -->
- **Linear mixed models (LMM).** Fit with `lmer()` using REML or ML estimation.
- **Generalized linear mixed models (GLMM).** Fit with `glmer()` using Laplace approximation or adaptive Gauss-Hermite quadrature.
- **Nonlinear mixed models (NLMM).** Fit with `nlmer()` using built-in self-starting models (`SSasymp`, `SSlogis`, `SSmicmen`, and others) or custom nonlinear functions.
- **Formula interface.** Supports lme4-style random-effects syntax, transforms such as `log(x)`, `scale(x)`, `poly(x, 2)`, and `factor(x)`, `offset()` terms, and `cbind()` binomial responses.
- **Tidy reporting.** Exports coefficient, random-effect, and model-fit tables as pandas DataFrames.
- **Inference tools.** Linear hypotheses, profile likelihood, bootstrap, confidence intervals for fixed effects and variance components (lme4's `.sig01`, ..., `.sigma`), and Satterthwaite and Kenward-Roger degrees of freedom.
- **Model comparison.** ANOVA (including Type III), `drop1()`, and `allFit()`.
- **Model selection.** AIC, AICc, and BIC rankings, normalized weights, and evidence sets.
- **Model validation.** Case-level, whole-group, and custom-partition cross-validation with weighted scoring and leakage checks.
- **Prediction uncertainty.** Conditional LMM and GLMM mean intervals with joint fixed- and random-effect covariance, plus prior variance for new groups.
- **Simulation and power analysis.** `simulate(newdata=, newparams=)` for planned designs, plus `powerSim()` and `powerCurve()` for sample size planning.
- **Diagnostics.** Dispersion and zero-inflation checks, influence measures, Cook's distance, leverage, VIF and GVIF, and condition indices.
- **Fit metrics.** Nakagawa marginal and conditional R² and adjusted and unadjusted ICC.
- **Fast startup.** Public objects load on demand, so lightweight imports avoid loading the modeling stack.
<!-- --8<-- [end:features] -->

## Installation

```bash
pip install mixedlm
```

mixedlm requires Python >= 3.11, NumPy >= 1.23.5, SciPy >= 1.14, and pandas >= 1.5.
Optional extras add polars input (`mixedlm[polars]`), plotting with matplotlib
(`mixedlm[plots]`), and nlopt optimizers (`mixedlm[optimizers]`). Building from
source requires a Rust toolchain; see the
[installation guide](https://mixedlm.readthedocs.io/en/latest/getting-started/installation/).

## Quick start

```python
import mixedlm as mlm

# Random intercept and slope for each subject
data = mlm.load_sleepstudy()
result = mlm.lmer("Reaction ~ Days + (Days | Subject)", data)
print(result.summary())  # Includes p-values via Satterthwaite DF

result.fixef()               # Fixed effects
result.ranef()               # Random effects (BLUPs)
result.VarCorr()             # Variance components
result.tidy(conf_int=True)   # Analysis-ready pandas table

# Binomial GLMM with successes / trials responses
cbpp = mlm.load_cbpp()
gm = mlm.glmer(
    "incidence / size ~ period + (1 | herd)", cbpp, family=mlm.families.Binomial()
)
print(gm.summary())
```

## Documentation

- [Quickstart](https://mixedlm.readthedocs.io/en/latest/getting-started/quickstart/) and [Coming from R](https://mixedlm.readthedocs.io/en/latest/getting-started/coming-from-r/)
- [Tutorials](https://mixedlm.readthedocs.io/en/latest/tutorials/linear-mixed-models/) for LMMs, GLMMs, NLMMs, inference, and power analysis
- [API reference](https://mixedlm.readthedocs.io/en/latest/api/models/)
- [Contributing](https://mixedlm.readthedocs.io/en/latest/contributing/), including development setup and CI
- [Changelog](https://github.com/Cameron-Lyons/mixedlm/blob/main/CHANGELOG.md)

## License

The mixedlm code uses the MIT License; see [LICENSE](https://github.com/Cameron-Lyons/mixedlm/blob/main/LICENSE). The bundled lme4
datasets retain their upstream GPL (>= 2) license, with attribution and license
text in [datasets/data](https://github.com/Cameron-Lyons/mixedlm/blob/main/python/mixedlm/datasets/data/README.md).

## Acknowledgments

This package is inspired by and aims to be compatible with R's lme4 package by Douglas Bates, Martin Maechler, Ben Bolker, and Steve Walker.
