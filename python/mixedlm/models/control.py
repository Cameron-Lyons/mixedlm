from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mixedlm.estimation.reml import AUTO_OPTIMIZER

_VALID_OPTIMIZERS = {
    "L-BFGS-B",
    "BFGS",
    "Nelder-Mead",
    "Powell",
    "trust-constr",
    "SLSQP",
    "TNC",
    "COBYLA",
    "COBYQA",
    "bobyqa",
    "nloptwrap_BOBYQA",
    "nloptwrap_NEWUOA",
    "nloptwrap_PRAXIS",
    "nloptwrap_SBPLX",
    "nloptwrap_COBYLA",
    "nloptwrap_NELDERMEAD",
}

_VALID_CHECK_ACTIONS = {"ignore", "warning", "message", "stop"}
_LME4_RANKX_ACTIONS = {"silent.drop.cols", "warn+drop.cols", "stop.deficient"}
_VALID_RANKX_ACTIONS = {
    "ignore",
    "warning",
    "message",
    "stop",
    "message+drop.cols",
    "warning+drop.cols",
    "stop+drop.cols",
} | _LME4_RANKX_ACTIONS


def _validate_common_control(
    *,
    optimizer: str,
    valid_optimizers: set[str],
    maxiter: int,
    boundary_tol: float,
    restart_edge: bool,
    check_nobs_vs_rankZ: str,
    check_nobs_vs_nlev: str,
    check_nlev_gtreq_5: str,
    check_nlev_gtr_1: str,
    check_scaleX: str,
    check_rankX: str,
) -> None:
    if optimizer not in valid_optimizers:
        raise ValueError(
            f"Unknown optimizer '{optimizer}'. Valid options: {', '.join(sorted(valid_optimizers))}"
        )

    if maxiter < 1:
        raise ValueError("maxiter must be at least 1")

    if boundary_tol < 0:
        raise ValueError("boundary_tol must be non-negative")
    if not isinstance(restart_edge, (bool, np.bool_)):
        raise ValueError("restart_edge must be a boolean")

    for name, value in [
        ("check_nobs_vs_rankZ", check_nobs_vs_rankZ),
        ("check_nobs_vs_nlev", check_nobs_vs_nlev),
        ("check_nlev_gtreq_5", check_nlev_gtreq_5),
        ("check_nlev_gtr_1", check_nlev_gtr_1),
        ("check_scaleX", check_scaleX),
    ]:
        if value not in _VALID_CHECK_ACTIONS:
            raise ValueError(f"{name} must be one of {_VALID_CHECK_ACTIONS}, got '{value}'")

    if check_rankX not in _VALID_RANKX_ACTIONS:
        raise ValueError(f"check_rankX must be one of {_VALID_RANKX_ACTIONS}, got '{check_rankX}'")


def _build_scipy_options(
    *,
    optimizer: str,
    maxiter: int,
    ftol: float,
    gtol: float,
    xtol: float,
    opt_ctrl: dict[str, Any],
) -> dict[str, Any]:
    options: dict[str, Any]
    if optimizer == "TNC":
        options = {"maxfun": maxiter, "ftol": ftol, "gtol": gtol, "xtol": xtol}
    else:
        options = {"maxiter": maxiter}

    if optimizer in ("L-BFGS-B", "BFGS"):
        options["gtol"] = gtol

    if optimizer == "L-BFGS-B":
        options["ftol"] = ftol

    if optimizer == "Nelder-Mead":
        options["xatol"] = xtol
        options["fatol"] = ftol

    if optimizer == "Powell":
        options["xtol"] = xtol
        options["ftol"] = ftol

    if optimizer == "trust-constr":
        options["gtol"] = gtol
        options["xtol"] = xtol

    if optimizer == "SLSQP":
        options["ftol"] = ftol

    if optimizer == "COBYLA":
        options["tol"] = xtol

    if optimizer.startswith("nloptwrap_"):
        options["ftol_abs"] = ftol
        options["xtol"] = xtol

    overrides = dict(opt_ctrl)
    if optimizer == "TNC" and "maxiter" in overrides:
        if "maxfun" not in overrides:
            overrides["maxfun"] = overrides["maxiter"]
        del overrides["maxiter"]
    if optimizer == "Powell":
        if "xatol" in overrides and "xtol" not in overrides:
            overrides["xtol"] = overrides["xatol"]
        if "fatol" in overrides and "ftol" not in overrides:
            overrides["ftol"] = overrides["fatol"]
        overrides.pop("xatol", None)
        overrides.pop("fatol", None)

    options.update(overrides)
    return options


@dataclass
class LmerControl:
    """Control parameters for linear mixed model fitting.

    This class provides fine-grained control over the optimization
    process when fitting linear mixed-effects models with `lmer()`.

    Parameters
    ----------
    optimizer : str, default "auto"
        Optimization algorithm to use. Options:
        - "auto": L-BFGS-B with exact native gradients and fixed tight
          tolerances (default). When it does not converge, ends with a large
          gradient, or leaves a variance scale of a correlated term near zero
          (any variance scale when ``restart_edge`` is False), COBYQA refits
          from the same start and the lower deviance is kept. Without native
          gradients (``use_rust=False``, no extension, or "cs"/"ar1"
          covariances) COBYQA fits alone. The fit's ``optimizer`` attribute
          records the method whose estimates were kept. "auto" is available
          for ``lmer`` only.
        - "COBYQA": Constrained Optimization BY Quadratic Approximations.
          Derivative-free and precise; its per-iteration overhead dominates
          the fit time of small models.
        - "bobyqa": Deprecated compatibility alias for "COBYQA"
        - "L-BFGS-B": Limited-memory BFGS with bounds; often much faster,
          but finite-difference gradients limit its precision unless
          ``use_analytic_gradient`` is set
        - "BFGS": BFGS without bounds
        - "Nelder-Mead": Simplex algorithm
        - "Powell": Powell's method
        - "trust-constr": Trust-region constrained
        - "SLSQP", "TNC", "COBYLA": Other SciPy methods
        - "nloptwrap_BOBYQA", "nloptwrap_NEWUOA", "nloptwrap_PRAXIS",
          "nloptwrap_SBPLX", "nloptwrap_COBYLA", "nloptwrap_NELDERMEAD":
          NLopt algorithms, when the optional nlopt package is installed
    maxiter : int, default 1000
        Maximum number of iterations for the optimizer.
    ftol : float, default 1e-8
        Function tolerance for convergence. NLopt optimizers use it as an
        absolute deviance tolerance, like lme4's ``nloptwrap``. Not used by
        "auto".
    gtol : float, default 1e-5
        Gradient tolerance for convergence. Not used by "auto".
    xtol : float, default 1e-8
        Parameter tolerance for convergence.
    boundary_tol : float, default 1e-4
        Tolerance for detecting boundary (singular) fits.
        If any variance component is smaller than this value,
        the fit is considered singular.
    restart_edge : bool, default True
        Check zero and near-zero variance scales for likelihood improvement.
        Restart the requested optimizer when needed, within its remaining budget.
    check_conv : bool, default True
        Whether to check convergence and warn if not converged.
    check_singular : bool, default True
        Whether to check for and warn about singular fits.
    calc_derivs : bool, default True
        Whether to calculate gradient/Hessian for variance-covariance.
    use_rust : bool, default True
        Whether to use Rust backend for optimization (if available).
    use_analytic_gradient : bool, default False
        Use prepared analytic gradients with the native backend and L-BFGS-B,
        BFGS, TNC, SLSQP, or trust-constr. False retains numerical derivatives.
        Python and structured-covariance fits retain numerical derivatives when
        required. "auto" always uses analytic gradients where available.
    em_init : bool, default False
        Whether to use EM-REML algorithm for initialization before
        switching to direct optimization. Can improve convergence for
        difficult models. Supports random intercepts, random slopes
        (correlated and uncorrelated), and multiple random effect terms.
    em_maxiter : int, default 50
        Maximum EM iterations if em_init=True.
    optCtrl : dict, optional
        Additional options passed directly to the optimizer.
        For COBYQA, supports SciPy's ``initial_tr_radius``, ``final_tr_radius``,
        ``maxfev``, and ``scale`` options. Legacy ``rhobeg``, ``rhoend``,
        ``maxfun``, and ``scaling_within_bounds`` names are also accepted.
        "auto" passes them to its COBYQA stage; an evaluation limit
        (``maxfev`` or ``maxfun``) also bounds its L-BFGS-B stage.
        NLopt optimizers accept ``initial_step`` (default 0.5, limited to a
        quarter of any finite bound range), a relative ``ftol``, ``ftol_abs``,
        and ``xtol_abs``.

    Examples
    --------
    >>> ctrl = LmerControl(optimizer="Nelder-Mead", maxiter=2000)
    >>> result = lmer("y ~ x + (1|group)", data, control=ctrl)

    >>> ctrl = LmerControl(optimizer="COBYQA")
    >>> result = lmer("y ~ x + (1|group)", data, control=ctrl)

    >>> ctrl = LmerControl(boundary_tol=1e-5, check_singular=False)
    >>> result = lmer("y ~ x + (x|group)", data, control=ctrl)
    """

    optimizer: str = AUTO_OPTIMIZER
    maxiter: int = 1000
    ftol: float = 1e-8
    gtol: float = 1e-5
    xtol: float = 1e-8
    boundary_tol: float = 1e-4
    check_conv: bool = True
    check_singular: bool = True
    calc_derivs: bool = True
    use_rust: bool = True
    em_init: bool = False
    em_maxiter: int = 50
    check_nobs_vs_rankZ: str = "ignore"
    check_nobs_vs_nlev: str = "ignore"
    check_nlev_gtreq_5: str = "warning"
    check_nlev_gtr_1: str = "stop"
    check_rankX: str = "message+drop.cols"
    check_scaleX: str = "warning"
    optCtrl: dict[str, Any] = field(default_factory=dict)
    restart_edge: bool = True
    use_analytic_gradient: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.use_analytic_gradient, (bool, np.bool_)):
            raise ValueError("use_analytic_gradient must be a boolean")
        _validate_common_control(
            optimizer=self.optimizer,
            valid_optimizers=_VALID_OPTIMIZERS | {AUTO_OPTIMIZER},
            maxiter=self.maxiter,
            boundary_tol=self.boundary_tol,
            restart_edge=self.restart_edge,
            check_nobs_vs_rankZ=self.check_nobs_vs_rankZ,
            check_nobs_vs_nlev=self.check_nobs_vs_nlev,
            check_nlev_gtreq_5=self.check_nlev_gtreq_5,
            check_nlev_gtr_1=self.check_nlev_gtr_1,
            check_scaleX=self.check_scaleX,
            check_rankX=self.check_rankX,
        )

    def get_scipy_options(
        self,
        optimizer: str | None = None,
        maxiter: int | None = None,
    ) -> dict[str, Any]:
        """Get options dict for scipy.optimize.minimize."""
        return _build_scipy_options(
            optimizer=optimizer if optimizer is not None else self.optimizer,
            maxiter=maxiter if maxiter is not None else self.maxiter,
            ftol=self.ftol,
            gtol=self.gtol,
            xtol=self.xtol,
            opt_ctrl=self.optCtrl,
        )

    def __repr__(self) -> str:
        return (
            f"LmerControl(optimizer='{self.optimizer}', maxiter={self.maxiter}, "
            f"boundary_tol={self.boundary_tol})"
        )


@dataclass
class GlmerControl:
    """Control parameters for generalized linear mixed model fitting.

    This class provides fine-grained control over the optimization
    process when fitting generalized linear mixed-effects models with `glmer()`.

    Parameters
    ----------
    optimizer : str, default "COBYQA"
        Optimization algorithm to use. Options:
        - "COBYQA": Constrained Optimization BY Quadratic Approximations -
          default. Derivative-free, so it tolerates the approximate inner
          PIRLS solve that can stop finite-difference gradient methods early.
        - "bobyqa": Deprecated compatibility alias for "COBYQA"
        - "L-BFGS-B": Limited-memory BFGS with bounds
        - "BFGS": BFGS without bounds
        - "Nelder-Mead": Simplex algorithm
        - "Powell": Powell's method
        - "trust-constr": Trust-region constrained
        - "SLSQP", "TNC", "COBYLA": Other SciPy methods
        - "nloptwrap_BOBYQA", "nloptwrap_NEWUOA", "nloptwrap_PRAXIS",
          "nloptwrap_SBPLX", "nloptwrap_COBYLA", "nloptwrap_NELDERMEAD":
          NLopt algorithms, when the optional nlopt package is installed
    maxiter : int, default 1000
        Maximum iterations per optimization stage; n_iter sums both stages.
    ftol : float, default 1e-8
        Function tolerance for convergence. NLopt optimizers use it as an
        absolute deviance tolerance, like lme4's ``nloptwrap``.
    gtol : float, default 1e-5
        Gradient tolerance for convergence.
    xtol : float, default 1e-8
        Parameter tolerance for convergence.
    boundary_tol : float, default 1e-4
        Tolerance for detecting boundary (singular) fits.
    restart_edge : bool, default True
        Check zero and near-zero variance scales and restart within each outer
        stage's remaining budget when positive variance improves the likelihood.
    check_conv : bool, default True
        Whether to check convergence and warn if not converged.
    check_singular : bool, default True
        Whether to check for and warn about singular fits.
    tolPwrss : float, default 1e-7
        Absolute tolerance for updates to the fixed effects and spherical
        random effects in PIRLS. Must be positive and finite.
    pirls_maxiter : int or None, default None
        Maximum inner PIRLS iterations per likelihood evaluation. None retains
        the backend default (100 for native fitting, 25 for Python fitting).
        This is independent of the outer optimizer's maxiter.
    compDev : bool, default True
        Whether to compute deviance (vs just optimize parameters).
    nAGQ0initStep : bool, default True
        Whether to optimize the nAGQ=0 approximation to initialize a joint
        likelihood fit. False uses the supplied/default theta and its PIRLS
        coefficients directly. Exact single-stage cases and nAGQ=0 need no
        additional initialization stage.
    em_init : bool, default False
        Whether to use EM-REML algorithm for initialization before
        switching to direct optimization. Runs a linear mixed model
        EM-REML to obtain starting theta values. Supports random intercepts,
        random slopes (correlated and uncorrelated), and multiple random
        effect terms.
    em_maxiter : int, default 50
        Maximum EM iterations if em_init=True.
    optCtrl : dict, optional
        Additional options passed directly to the optimizer.
        For COBYQA, supports SciPy's ``initial_tr_radius``, ``final_tr_radius``,
        ``maxfev``, and ``scale`` options. Legacy ``rhobeg``, ``rhoend``,
        ``maxfun``, and ``scaling_within_bounds`` names are also accepted.
        NLopt optimizers accept ``initial_step`` (default 0.5, limited to a
        quarter of any finite bound range), a relative ``ftol``, ``ftol_abs``,
        and ``xtol_abs``.

    Examples
    --------
    >>> ctrl = GlmerControl(optimizer="Nelder-Mead", maxiter=2000)
    >>> result = glmer("y ~ x + (1|group)", data, family=Binomial(), control=ctrl)

    >>> ctrl = GlmerControl(optimizer="COBYQA")
    >>> result = glmer("y ~ x + (1|group)", data, family=Binomial(), control=ctrl)

    >>> ctrl = GlmerControl(tolPwrss=1e-8, nAGQ0initStep=False)
    >>> result = glmer("y ~ x + (1|group)", data, family=Binomial(), control=ctrl)
    """

    optimizer: str = "COBYQA"
    maxiter: int = 1000
    ftol: float = 1e-8
    gtol: float = 1e-5
    xtol: float = 1e-8
    boundary_tol: float = 1e-4
    check_conv: bool = True
    check_singular: bool = True
    tolPwrss: float = 1e-7
    compDev: bool = True
    nAGQ0initStep: bool = True
    em_init: bool = False
    em_maxiter: int = 50
    check_nobs_vs_rankZ: str = "ignore"
    check_nobs_vs_nlev: str = "ignore"
    check_nlev_gtreq_5: str = "warning"
    check_nlev_gtr_1: str = "stop"
    check_rankX: str = "message+drop.cols"
    check_scaleX: str = "warning"
    optCtrl: dict[str, Any] = field(default_factory=dict)
    pirls_maxiter: int | None = None
    restart_edge: bool = True

    def __post_init__(self) -> None:
        from mixedlm.estimation.pirls_control import validate_pirls_controls

        validate_pirls_controls(self.pirls_maxiter, self.tolPwrss, tol_name="tolPwrss")
        if not isinstance(self.nAGQ0initStep, (bool, np.bool_)):
            raise ValueError("nAGQ0initStep must be a boolean")
        _validate_common_control(
            optimizer=self.optimizer,
            valid_optimizers=_VALID_OPTIMIZERS,
            maxiter=self.maxiter,
            boundary_tol=self.boundary_tol,
            restart_edge=self.restart_edge,
            check_nobs_vs_rankZ=self.check_nobs_vs_rankZ,
            check_nobs_vs_nlev=self.check_nobs_vs_nlev,
            check_nlev_gtreq_5=self.check_nlev_gtreq_5,
            check_nlev_gtr_1=self.check_nlev_gtr_1,
            check_scaleX=self.check_scaleX,
            check_rankX=self.check_rankX,
        )

    def get_scipy_options(
        self,
        optimizer: str | None = None,
        maxiter: int | None = None,
    ) -> dict[str, Any]:
        """Get options dict for scipy.optimize.minimize."""
        return _build_scipy_options(
            optimizer=optimizer if optimizer is not None else self.optimizer,
            maxiter=maxiter if maxiter is not None else self.maxiter,
            ftol=self.ftol,
            gtol=self.gtol,
            xtol=self.xtol,
            opt_ctrl=self.optCtrl,
        )

    def __repr__(self) -> str:
        return (
            f"GlmerControl(optimizer='{self.optimizer}', maxiter={self.maxiter}, "
            f"boundary_tol={self.boundary_tol}, tolPwrss={self.tolPwrss}, "
            f"pirls_maxiter={self.pirls_maxiter})"
        )


def lmerControl(
    optimizer: str = AUTO_OPTIMIZER,
    maxiter: int = 1000,
    ftol: float = 1e-8,
    gtol: float = 1e-5,
    xtol: float = 1e-8,
    boundary_tol: float = 1e-4,
    check_conv: bool = True,
    check_singular: bool = True,
    calc_derivs: bool = True,
    use_rust: bool = True,
    em_init: bool = False,
    em_maxiter: int = 50,
    check_nobs_vs_rankZ: str = "ignore",
    check_nobs_vs_nlev: str = "ignore",
    check_nlev_gtreq_5: str = "warning",
    check_nlev_gtr_1: str = "stop",
    check_rankX: str = "message+drop.cols",
    check_scaleX: str = "warning",
    optCtrl: dict[str, Any] | None = None,
    restart_edge: bool = True,
    use_analytic_gradient: bool = False,
) -> LmerControl:
    """Create a control object for lmer().

    This is a convenience function that creates an LmerControl object.
    See LmerControl for parameter documentation.

    Returns
    -------
    LmerControl
        Control object for lmer().

    Examples
    --------
    >>> ctrl = lmerControl(optimizer="Nelder-Mead", maxiter=2000)
    >>> result = lmer("y ~ x + (1|group)", data, control=ctrl)
    """
    return LmerControl(
        use_analytic_gradient=use_analytic_gradient,
        restart_edge=restart_edge,
        optimizer=optimizer,
        maxiter=maxiter,
        ftol=ftol,
        gtol=gtol,
        xtol=xtol,
        boundary_tol=boundary_tol,
        check_conv=check_conv,
        check_singular=check_singular,
        calc_derivs=calc_derivs,
        use_rust=use_rust,
        em_init=em_init,
        em_maxiter=em_maxiter,
        check_nobs_vs_rankZ=check_nobs_vs_rankZ,
        check_nobs_vs_nlev=check_nobs_vs_nlev,
        check_nlev_gtreq_5=check_nlev_gtreq_5,
        check_nlev_gtr_1=check_nlev_gtr_1,
        check_rankX=check_rankX,
        check_scaleX=check_scaleX,
        optCtrl=optCtrl or {},
    )


def glmerControl(
    optimizer: str = "COBYQA",
    maxiter: int = 1000,
    ftol: float = 1e-8,
    gtol: float = 1e-5,
    xtol: float = 1e-8,
    boundary_tol: float = 1e-4,
    check_conv: bool = True,
    check_singular: bool = True,
    tolPwrss: float = 1e-7,
    compDev: bool = True,
    nAGQ0initStep: bool = True,
    em_init: bool = False,
    em_maxiter: int = 50,
    check_nobs_vs_rankZ: str = "ignore",
    check_nobs_vs_nlev: str = "ignore",
    check_nlev_gtreq_5: str = "warning",
    check_nlev_gtr_1: str = "stop",
    check_rankX: str = "message+drop.cols",
    check_scaleX: str = "warning",
    optCtrl: dict[str, Any] | None = None,
    pirls_maxiter: int | None = None,
    restart_edge: bool = True,
) -> GlmerControl:
    """Create a control object for glmer().

    This is a convenience function that creates a GlmerControl object.
    See GlmerControl for parameter documentation.

    Returns
    -------
    GlmerControl
        Control object for glmer().

    Examples
    --------
    >>> ctrl = glmerControl(optimizer="Nelder-Mead", maxiter=2000)
    >>> result = glmer("y ~ x + (1|group)", data, family=Binomial(), control=ctrl)
    """
    return GlmerControl(
        restart_edge=restart_edge,
        optimizer=optimizer,
        maxiter=maxiter,
        ftol=ftol,
        gtol=gtol,
        xtol=xtol,
        boundary_tol=boundary_tol,
        check_conv=check_conv,
        check_singular=check_singular,
        tolPwrss=tolPwrss,
        pirls_maxiter=pirls_maxiter,
        compDev=compDev,
        nAGQ0initStep=nAGQ0initStep,
        em_init=em_init,
        em_maxiter=em_maxiter,
        check_nobs_vs_rankZ=check_nobs_vs_rankZ,
        check_nobs_vs_nlev=check_nobs_vs_nlev,
        check_nlev_gtreq_5=check_nlev_gtreq_5,
        check_nlev_gtr_1=check_nlev_gtr_1,
        check_rankX=check_rankX,
        check_scaleX=check_scaleX,
        optCtrl=optCtrl or {},
    )
