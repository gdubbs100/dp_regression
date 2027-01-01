import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve
from jax.scipy.special import logsumexp

import numpyro as numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, log_likelihood

## based on this example:
# https://num.pyro.ai/en/0.7.2/examples/gp.html

def squared_exponential_kernel(
        X: jax.Array,
        Z: jax.Array,
        length: jax.Array,
        var: jax.Array,
        noise: jax.Array,
        jitter:float = 1.0e-6,
        include_noise: bool = True
    ) -> jax.Array:
        deltaXsq = jnp.power((X[:, None] - Z) / length, 2.0)
        k = var * jnp.exp(-0.5 * deltaXsq)
        if include_noise:
            k += (noise + jitter) * jnp.eye(X.shape[0])
        return k

class GaussianProcess:

    def __init__(
            self, 
            kernel: callable, 
            sampler_kernel: callable,
            rng_key: jax.Array,
            pred_key: jax.Array
        ):
        self.kernel = kernel
        self.sampler_kernel = sampler_kernel
        self.rng_key = rng_key
        self.pred_key = pred_key
        self.posterior_samples = None

    def model(self, X, y):
        # set uninformative log-normal priors on our three kernel hyperparams
        var = numpyro.sample("kernel_var", dist.LogNormal(0.0, 10.0))
        noise = numpyro.sample("kernel_noise", dist.LogNormal(0.0, 10.0))
        length = numpyro.sample("kernel_length", dist.LogNormal(0.0, 10.0))

        # compute kernel
        k = self.kernel(
             X=X, Z=X, var=var, length=length, noise=noise
        )

        numpyro.sample(
            "y",
            dist.MultivariateNormal(
                loc=jnp.zeros(X.shape[0]),
                covariance_matrix=k
            ),
            obs=y
        )

    def fit(self, X: jnp.array, y: jnp.array):

        sampler_kernel = self.sampler_kernel(
            self.model, 
            max_tree_depth=10, 
            target_accept_prob = 0.8
        )
        self.sampler = MCMC(
            sampler_kernel, num_samples = 500, num_warmup = 500
        )
        self.sampler.run(self.rng_key, X, y)
        # predictions condition on the training data
        self.X_train, self.y_train = X, y
        self.posterior_samples = self.sampler.get_samples()

    def _predict(
            self, 
            pred_key: jax.Array,
            X_train: jax.Array, 
            y_train: jax.Array,
            X_test: jax.Array,
            var: jax.Array, 
            length: jax.Array, 
            noise: jax.Array
        ) -> tuple:
        k_pp = self.kernel(
             X_test, X_test, var=var, length=length, noise=noise, include_noise = True
        )
        k_pX = self.kernel(
             X_test, X_train, var=var, length=length, noise=noise, include_noise = False
        )
        k_XX = self.kernel(
             X_train, X_train, var=var, length=length, noise=noise, include_noise = True
        )
        # cholesky solve, as an explicit inverse is too inaccurate in float32 (gives sd = 0)
        k_XX_chol = cho_factor(k_XX, lower=True)
        K = k_pp - jnp.matmul(k_pX, cho_solve(k_XX_chol, jnp.transpose(k_pX)))
        sd = jnp.sqrt(jnp.clip(jnp.diag(K), min=0.0)) # includes observation noise
        mean = jnp.matmul(k_pX, cho_solve(k_XX_chol, y_train))
        pred = mean + sd * jax.random.normal(pred_key, X_test.shape[:1])

        return mean, sd, pred

    def predict(self, X: jax.Array) -> dict:
        """
        Predictive mean, sd (including noise) and a draw of y at X, for each
        posterior sample. All (S, N)
        """
        assert self.posterior_samples is not None, "You need to call fit before predict"

        s = self.posterior_samples
        keys = jax.random.split(self.pred_key, s['kernel_var'].shape[0])
        means, sds, preds = jax.vmap(
             lambda k, v, l, n: self._predict(
                  k, self.X_train, self.y_train, X, v, l, n
             ))(
                  keys, 
                  s["kernel_var"], 
                  s["kernel_length"], 
                  s["kernel_noise"]
                )
        
        return {"mean": means, "sd": sds, "obs": preds}

    def conditional_mean(self, X):
        """
        E[y | X] for each posterior sample, (S, N)
        """
        return self.predict(X)["mean"]

    def log_loss(self, X, y):
        """
        Mean negative log posterior predictive density of y given X (lower is better)
        """
        assert self.posterior_samples is not None, "You need to call fit before log_loss"

        predictions = self.predict(X)
        log_lik = dist.Normal(predictions["mean"], predictions["sd"]).log_prob(y)  # (S, N)

        # average the likelihood (not the log likelihood) over posterior samples
        log_pred = logsumexp(log_lik, axis=0) - jnp.log(log_lik.shape[0])  # (N,)

        return -log_pred.mean()



    