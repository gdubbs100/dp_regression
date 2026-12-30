import jax
import jax.numpy as jnp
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
