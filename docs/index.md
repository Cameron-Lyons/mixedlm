# mixedlm

mixedlm fits mixed-effects models in Python with an API inspired by R's [lme4](https://github.com/lme4/lme4) package. It has a Rust backend for matrix factorizations and likelihood evaluations, and accepts both pandas and polars DataFrames.

## Features

--8<-- "README.md:features"

## Quick example

```python
import mixedlm as mlm

# Load example data
data = mlm.load_sleepstudy()

# Fit a random intercept and slope model
result = mlm.lmer("Reaction ~ Days + (Days | Subject)", data)

# View results with p-values (Satterthwaite DF)
print(result.summary())

# Extract components
result.fixef()      # Fixed effects
result.ranef()      # Random effects (BLUPs)
result.VarCorr()    # Variance components
result.confint()    # Wald confidence intervals
```

## Why mixedlm?

| Feature | mixedlm | statsmodels | lme4 (R) |
|---------|---------|-------------|----------|
| Formula syntax | lme4-style | Different | Native |
| GLMM support | Yes (Laplace + AGQ) | Limited | Yes |
| NLMM support | Yes | No | Yes |
| P-values | Satterthwaite/KR | Wald only | lmerTest |
| Power analysis | Built-in | No | simr package |
| DataFrame support | pandas + polars | pandas only | data.frame |

## Installation

```bash
pip install mixedlm
```

See [Installation](getting-started/installation.md) for optional dependencies and building from source.

## Getting started

- [Installation](getting-started/installation.md). Install mixedlm and optional dependencies.
- [Quickstart](getting-started/quickstart.md). Fit your first mixed model in 5 minutes.
- [Coming from R](getting-started/coming-from-r.md). Translation guide for lme4 users.

## Documentation

### Tutorials

Step-by-step guides for common workflows:

- [Linear mixed models](tutorials/linear-mixed-models.md). Random intercepts, slopes, nested, and crossed effects.
- [Generalized linear mixed models](tutorials/glmm.md). Binomial, Poisson, and negative binomial models.
- [Nonlinear mixed models](tutorials/nlmm.md). Self-starting models and custom nonlinear functions.
- [Statistical inference](tutorials/inference.md). Hypothesis testing, confidence intervals, and estimated marginal means.
- [Power analysis](tutorials/power-analysis.md). Sample size planning with simulation.

### Background

Mathematical and statistical foundations:

- [Estimation methods](background/estimation.md). REML, ML, Laplace approximation, and adaptive quadrature.
- [Degrees of freedom](background/degrees-of-freedom.md). Satterthwaite and Kenward-Roger approximations.
- [Formula syntax](background/formula-syntax.md). Reference for random effects notation and formula transforms.

### API reference

Documentation of public functions and classes:

- [Models](api/models.md). `lmer`, `glmer`, `nlmer`, and control classes.
- [Results](api/results.md). Result objects and their methods.
- [Inference](api/inference.md). Parallel execution, linear hypotheses, cross-validation, `anova`, `allFit`, `emmeans`, `bootMer`, and profile likelihood.
- [Families](api/families.md). Distribution families for GLMMs.
- [Diagnostics](api/diagnostics.md). Dispersion, zero-inflation, influence measures, and plots.
- [Power](api/power.md). `powerSim`, `powerCurve`, and `extend`.
- [Datasets](api/datasets.md). Built-in example datasets.
- [Utilities](api/utilities.md). Helper functions and lme4 compatibility.

## License

mixedlm uses the MIT License. See [LICENSE](https://github.com/Cameron-Lyons/mixedlm/blob/main/LICENSE) for details.

## Acknowledgments

This package is inspired by and aims to be compatible with R's lme4 package by Douglas Bates, Martin Maechler, Ben Bolker, and Steve Walker.
