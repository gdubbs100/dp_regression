import jax
import jax.numpy as jnp
import numpy as np
from numpyro.diagnostics import split_gelman_rubin
from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error
)
def calculate_model_metrics(
        X: jax.Array, 
        y: jax.Array, 
        model, 
        y_std: float = None
    ) -> dict:

    """
    Metrics from model class (log loss).
    Note adding log(y_std) converts log_loss back to raw units
    """

    log_loss = model.log_loss(X, y)
    if y_std is not None:
        return {
            'log_loss': (log_loss + jnp.log(y_std)).item()
        }
    else:
        return {
            'log_loss':log_loss.item()
        }
    
def calculate_sklearn_metrics(
        y_true: jax.Array, 
        y_pred: jax.Array, 
        y_std: float = None
    ) -> dict:

    """
    Calculates MAE, RMSE from sklearn
    Multiply by y_std to convert back to original units
    """
    rmse = root_mean_squared_error(
        y_true = y_true,
        y_pred = y_pred
    )
    mae = mean_absolute_error(
        y_true = y_true,
        y_pred = y_pred
    )

    if y_std is not None:
        return {
            'rmse': y_std * rmse,
            'mae': y_std * mae
        }
    else:
        return {
            'rmse': rmse,
            'mae': mae
        }

def calculate_all_metrics(
        X: jax.Array,
        y: jax.Array,
        y_pred: jax.Array,
        model,
        y_std: float = None
    ) -> dict:
    model_metrics = calculate_model_metrics(
        X, y, model, y_std
    )
    sklearn_metrics = calculate_sklearn_metrics(
        y, y_pred, y_std
    )
    all_metrics = model_metrics | sklearn_metrics
    return all_metrics

def calculate_interval_metrics(
        y_true: jax.Array,
        y_draws: jax.Array,
        y_std: float = 1.0,
        noise_sd: jax.Array = None
    ) -> dict:

    """
    Coverage and average width of the central 95% predictive interval
    Widths are multiplied by y_std to convert back to original units

    y_draws: (S, N) draws of y from the posterior predictive
    noise_sd: (N,) true noise sd at each point. If given, points are also split into
    low and high noise (at the geometric midpoint of the smallest and largest sd), as
    good overall coverage can hide intervals too wide in one and too narrow in the other
    """
    y_true = np.asarray(y_true)
    lo, hi = np.percentile(np.asarray(y_draws), [2.5, 97.5], axis=0)
    covered = (y_true >= lo) & (y_true <= hi)
    width = y_std * (hi - lo)

    subsets = {'': np.ones(len(y_true), dtype=bool)}
    if noise_sd is not None:
        noise_sd = np.asarray(noise_sd)
        is_high = noise_sd > np.sqrt(noise_sd.min() * noise_sd.max())
        subsets |= {'_low_noise': ~is_high, '_high_noise': is_high}

    metrics = {}
    for suffix, mask in subsets.items():
        metrics[f'coverage_95{suffix}'] = covered[mask].mean().item() if mask.any() else None
        metrics[f'width_95{suffix}'] = width[mask].mean().item() if mask.any() else None
    return metrics

def calculate_sampler_diagnostics(model, X: jax.Array) -> dict:

    """
    Number of divergent samples, and the largest split r-hat of E[y | x] over X.
    We use r-hat of predictions, as parameters of a mixture can switch labels
    """
    means = np.asarray(model.conditional_mean(X))[None]  # (1 chain, S, N)
    return {
        'divergences': int(model.sampler.get_extra_fields()['diverging'].sum()),
        'max_rhat': float(np.max(split_gelman_rubin(means)))
    }
