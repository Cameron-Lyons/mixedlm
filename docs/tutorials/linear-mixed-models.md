# Linear mixed models

This tutorial covers linear mixed models (LMMs), including random intercepts, random slopes, nested and crossed designs, predictions, and diagnostics.

## When to use LMMs

Use linear mixed models when:

- Data has a hierarchical/grouped structure (students within schools, measurements within subjects)
- Observations within groups are correlated
- You want to estimate both population-level effects and group-specific deviations
- You have random sampling of groups from a larger population

## Random intercept model

The simplest mixed model allows intercepts to vary by group.

### Example: sleep study

```python
import mixedlm as mlm

data = mlm.load_sleepstudy()
print(data.head())
```

Fit a random intercept model:

```python
model = mlm.lmer("Reaction ~ Days + (1 | Subject)", data)
print(model.summary())
```

The formula `(1 | Subject)` specifies a random intercept for each Subject. The model is:

\[
y_{ij} = \beta_0 + \beta_1 \text{Days}_{ij} + u_j + \epsilon_{ij}
\]

where \(u_j \sim N(0, \sigma^2_u)\) is the random intercept for subject \(j\).

### Interpreting results

```python
# Fixed effects: population-level estimates
model.fixef()

# Random effects: subject-specific deviations from population mean
model.ranef()

# Variance components
model.VarCorr()
```

The variance components show how much variability is due to between-subject differences vs. within-subject residual variation.

## Random intercept and slope model

Allow both intercepts and slopes to vary by group:

```python
model = mlm.lmer("Reaction ~ Days + (Days | Subject)", data)
print(model.summary())
```

The formula `(Days | Subject)` includes:

- Random intercept (baseline reaction time varies by subject)
- Random slope (effect of sleep deprivation varies by subject)
- Correlation between intercept and slope

### Interpreting correlation

```python
vc = model.VarCorr()
print(vc)
```

The correlation tells you if subjects with higher baseline reaction times show larger or smaller effects of sleep deprivation.

## Uncorrelated random effects

Force random effects to be uncorrelated with `||`:

```python
model = mlm.lmer("Reaction ~ Days + (Days || Subject)", data)
```

This fits:
- Random intercept variance
- Random slope variance
- No correlation parameter

Use this when:
- You want a simpler model
- Correlation is not of interest
- The full model has convergence issues

## Nested random effects

When groups are nested (e.g., students within schools within districts):

```py
# Classrooms nested within schools
model = mlm.lmer("score ~ treatment + (1 | school/classroom)", data)

# Equivalent to:
model = mlm.lmer("score ~ treatment + (1 | school) + (1 | school:classroom)", data)
```

### Example: pastes data

```python
pastes = mlm.load_pastes()

# Samples nested within batches
model = mlm.lmer("strength ~ (1 | batch/sample)", pastes)
print(model.summary())
```

## Crossed random effects

When groups are crossed (not nested):

```py
# Items crossed with subjects
model = mlm.lmer("rating ~ (1 | subject) + (1 | item)", data)
```

### Example: penicillin assay

Every sample is tested on every plate, so the two grouping factors are crossed:

```python
penicillin = mlm.load_penicillin()

model = mlm.lmer("diameter ~ 1 + (1 | plate) + (1 | sample)", penicillin)
print(model.VarCorr())
```

The larger `load_insteval()` dataset (73,421 ratings) has students crossed with
instructors; fitting it takes longer than these small examples.

## Multiple random slopes

Include multiple random slopes:

```py
model = mlm.lmer("y ~ x1 + x2 + (x1 + x2 | group)", data)
```

This estimates:

- Random intercept
- Random slopes for x1 and x2
- Covariance matrix for all three random effects

## REML vs ML estimation

By default, mixedlm uses REML (Restricted Maximum Likelihood):

```python
# REML (default) - better variance estimates
model_reml = mlm.lmer("Reaction ~ Days + (Days | Subject)", data, REML=True)

# ML - needed for likelihood ratio tests of fixed effects
model_ml = mlm.lmer("Reaction ~ Days + (Days | Subject)", data, REML=False)
```

Use ML when comparing models with different fixed effects. Use REML for final variance estimates.

## Model comparison

### Comparing random effects structures

Compare models with different random effects using likelihood ratio tests:

```python
# Random intercept only
m1 = mlm.lmer("Reaction ~ Days + (1 | Subject)", data, REML=False)

# Random intercept and slope
m2 = mlm.lmer("Reaction ~ Days + (Days | Subject)", data, REML=False)

# Likelihood ratio test
mlm.anova(m1, m2)
```

!!! note
    Use `REML=False` when comparing models with different random effects structures.

### Comparing fixed effects

For fixed effects comparisons, use Type III ANOVA or drop1. The cake data has
two crossed treatment factors, with replicates nested in recipes:

```python
cake = mlm.load_cake()
cake_model = mlm.lmer("angle ~ recipe * temperature + (1 | recipe:replicate)", cake)

# Type III ANOVA (marginal tests)
mlm.anova_type3(cake_model)

# Single term deletions
cake_model.drop1(cake)
```

## Predictions

### Conditional predictions

Include random effects in predictions (default):

```python
import pandas as pd

model = mlm.lmer("Reaction ~ Days + (Days | Subject)", data)
new_data = pd.DataFrame({"Days": [0.0, 5.0, 9.0], "Subject": ["308", "308", "309"]})

# Predictions for observed subjects
model.predict()

# Predictions for new data with known subjects
model.predict(newdata=new_data)
```

### Marginal predictions

Exclude random effects (set to zero):

```python
model.predict(newdata=new_data, re_form="~0")
```

### Prediction uncertainty

Request pointwise uncertainty for the conditional mean or a future observation:

```python
# Mean prediction with its standard error and confidence interval
mean_ci = model.predict(newdata=new_data, se_fit=True, interval="confidence")

# Future observation interval, including residual variation
future_pi = model.predict(newdata=new_data, interval="prediction")
```

For known groups, these intervals use the full joint covariance of fixed and random effects,
including correlated random slopes. For unseen groups, allow the level explicitly; the random
effect is centered at zero and its fitted population covariance is included in the uncertainty:

```python
new_subject_data = pd.DataFrame({"Days": [0.0, 5.0], "Subject": ["new", "new"]})
new_group_pi = model.predict(
    newdata=new_subject_data,
    allow_new_levels=True,
    interval="prediction",
)
```

`se_fit` is the standard error of the predicted mean. A prediction interval is wider because
its bounds also include the residual variance.

## Handling convergence issues

### Check convergence

```python
conv = mlm.checkConv(model)
if not conv.converged:
    print(conv.messages)
```

### Try different optimizers

```python
# Use allFit to try multiple optimizers
all_results = model.allFit(data)
print(all_results.summary)
```

### EM-REML initialization

When direct optimization does not converge from default starting values, use EM-REML initialization to find starting parameters:

```python
ctrl = mlm.LmerControl(em_init=True, em_maxiter=50)
model = mlm.lmer("Reaction ~ Days + (Days | Subject)", data, control=ctrl)
```

### Simplify random effects

If the full model won't converge:

1. Remove correlation: `(Days || Subject)` instead of `(Days | Subject)`
2. Remove random slopes: `(1 | Subject)` instead of `(Days | Subject)`
3. Check for near-zero variance components

### Singular fits

A singular fit means some variance component is estimated at zero:

```python
if model.is_singular():
    print("Model has singular fit - consider simplifying random effects")
```

## Diagnostics

### Residual plots

```python
from mixedlm.diagnostics import plot_diagnostics

plot_diagnostics(model)
```

This creates:

- Residuals vs fitted values
- Q-Q plot of residuals
- Scale-location plot
- Residuals by group

### Influence measures

```python
from mixedlm.diagnostics import cooks_distance, influence

# Full influence diagnostics
inf = influence(model)

# Cook's distance
cd = cooks_distance(inf)
```

## Complete example

```python
import mixedlm as mlm

# Load data
data = mlm.load_sleepstudy()

# Fit model
model = mlm.lmer("Reaction ~ Days + (Days | Subject)", data)

# Summary with p-values
print(model.summary())

# Variance components
print(model.VarCorr())

# Profile confidence intervals
ci = model.confint(method="profile")
print(ci)

# Check for influential observations
from mixedlm.diagnostics import cooks_distance
cd = cooks_distance(model)
print(f"Max Cook's distance: {cd.max():.3f}")

# Predictions
fitted = model.fitted()
```
