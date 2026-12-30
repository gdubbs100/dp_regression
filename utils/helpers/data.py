import jax
from jax import random



def train_test_split(
        X: jax.Array, 
        y: jax.Array, 
        test_share: float, 
        rng_key: jax.Array
    ) -> tuple[jax.Array]:

    indices = random.permutation(rng_key, X.shape[0])
    split_point = int(X.shape[0]*(1-test_share)//1)
    train_indices = indices[:split_point]
    test_indices = indices[split_point:]

    X_train, X_test, y_train, y_test = (
        X[train_indices], X[test_indices], y[train_indices], y[test_indices]
    )
    return X_train, X_test, y_train, y_test

