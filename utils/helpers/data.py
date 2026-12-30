import jax.numpy as jnp
from jax import random


def train_test_split(
        X: jnp.array, 
        y: jnp.array, 
        test_share: float, 
        rng_key: int
    ) -> tuple[jnp.array]:

    indices = random.permutation(rng_key, X.shape[0])
    split_point = int(X.shape[0]*(1-test_share)//1)
    train_indices = indices[:split_point]
    test_indices = indices[split_point:]

    X_train, X_test, y_train, y_test = (
        X[train_indices], X[test_indices], y[train_indices], y[test_indices]
    )
    return X_train, X_test, y_train, y_test

# if __name__=="__main__":
#     X = jnp.ones(shape=(100,20))
#     y = jnp.ones(shape=(100,))
#     test_share = 0.5
#     rng_key = random.key(0)

#     a, b, c, d = train_test_split(X, y, test_share, rng_key)
#     print(a.shape)
#     print(b.shape)
#     print(c.shape)
#     print(d.shape)