import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

import numpyro as numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, Predictive, log_likelihood

def log_stickbreak(v):
    pad = [[0, 0]] * (v.ndim - 1)
    log_v = jnp.pad(jnp.log(v), pad + [[0, 1]])
    log_remaining = jnp.pad(jnp.cumsum(jnp.log1p(-v), -1), pad + [[1, 0]])
    return log_v + log_remaining


class DPGLM:

    def __init__(
            self, 
            sampler_kernel: callable, 
            max_components: int,
            rng_key: jax.Array,
            pred_key: jax.Array
        ):
        self.sampler_kernel = sampler_kernel
        self.max_components = max_components
        self.rng_key = rng_key
        self.pred_key = pred_key
        self.posterior_samples = None

    def model(self, X, y, K):
            # ensure at least 2 dim while maintaining batch dim
            X = (X[..., None] if X.ndim == 1 else X)
            N = X.shape[0]
            P = X.shape[1]

            alpha = numpyro.sample('alpha', dist.Gamma(2, 1))
            with numpyro.plate('mixture_weights', K - 1):
                v = numpyro.sample('v', dist.Beta(1, alpha))
            log_eta = log_stickbreak(v)
            numpyro.deterministic('eta', jnp.exp(log_eta))

            with numpyro.plate('components', K):
                x_loc = numpyro.sample('x_loc', dist.Normal(0., 1.).expand([P]).to_event(1))
                x_scale = numpyro.sample('x_scale', dist.LogNormal(-1, 0.5).expand([P]).to_event(1))
                main_betas = numpyro.sample('main_betas', dist.Normal(0., 1.).expand([P + 1]).to_event(1))  # (K, P + 1)
                sigma = numpyro.sample('sigma', dist.Gamma(5, 10))                                # (K,)

            # we create the design matrix here to avoid clustering on the intercept. 
            # TODO: can we make this consistent with logistic_stickbreaking.py?
            X_design = jnp.column_stack([jnp.ones(N), X])
            mu = X_design @ main_betas.T   # (N, P+1) @ (P+1, K) → (N, K)

            log_w = log_eta + dist.Normal(x_loc, x_scale).to_event(1).log_prob(X[:, None, :])

            with numpyro.plate('data', N):
                ## represent X as a mixture of normals
                numpyro.sample(
                    'x_obs',
                    dist.MixtureSameFamily(
                        dist.Categorical(logits=log_eta),
                        dist.Normal(x_loc, x_scale).to_event(1),
                    ),
                    obs=X,
                )
                numpyro.sample(
                    'obs',
                    dist.MixtureSameFamily(
                        mixing_distribution = dist.Categorical(logits = log_w),
                        component_distribution = dist.Normal(mu, sigma)
                    ),
                    obs = y,
                )

    def fit(self, X: jnp.array, y: jnp.array):


        sampler_kernel = self.sampler_kernel(
            self.model, 
            max_tree_depth=10, 
            target_accept_prob = 0.8
        )
        self.sampler = MCMC(sampler_kernel, num_samples = 500, num_warmup = 500)
        self.sampler.run(self.rng_key, X, y, self.max_components)
        self.posterior_samples = self.sampler.get_samples()
    
    def predict(self, X):
        assert self.posterior_samples is not None, "You need to call fit before predict"
        predictive = Predictive(
            self.model, 
            posterior_samples=self.posterior_samples
        )

        predictions = predictive(
            self.pred_key, X, None, self.max_components
        )

        return predictions

    def cluster_predictions(self, X):
        """
        Regression line and probability of every cluster at X, for each posterior sample

        Returns mu and weights, both (S, N, K). weights is p(z = k | x), which varies
        with x, unlike the global cluster weights eta (S, K) in the model
        """
        assert self.posterior_samples is not None, "You need to call fit before log_loss"
        
        X = X[..., None] if X.ndim == 1 else X
        s = self.posterior_samples

        X_design = jnp.column_stack([jnp.ones(X.shape[0]), X])
        mu = jnp.einsum('np,skp->snk', X_design, s['main_betas'])

        # p(z = k | x) ∝ eta_k N(x | x_loc_k, x_scale_k)
        log_eta = log_stickbreak(s['v'])[:, None, :]    # (S, 1, K)
        log_px = dist.Normal(
            s['x_loc'][:, None], s['x_scale'][:, None]
        ).to_event(1).log_prob(X[None, :, None, :])     # (S, N, K)

        weights = jax.nn.softmax(log_eta + log_px, axis=-1)
        return mu, weights

    def conditional_mean(self, X):
        """
        E[y | X] for each posterior sample, averaging over clusters, (S, N)
        """
        mu, weights = self.cluster_predictions(X)
        return (mu * weights).sum(axis=-1)

    def cluster_probs(self, X, y=None):
        """
        Probability that each point belongs to each cluster, (N, K)

        p(z = k | x, y) if y is given, otherwise p(z = k | x)
        """
        mu, weights = self.cluster_predictions(X)
        if y is None:
            return weights.mean(axis=0)

        sigma = self.posterior_samples['sigma'][:, None, :]  # (S, 1, K)
        log_joint = jnp.log(weights) + dist.Normal(mu, sigma).log_prob(y[None, :, None])

        # normalise over clusters within each sample, then average over samples
        return jax.nn.softmax(log_joint, axis=-1).mean(axis=0)

    def log_loss(self, X, y):
        """
        Mean negative log posterior predictive density of y given X (lower is better)
        """
        assert self.posterior_samples is not None, "You need to call fit before log_loss"

        # log p(y_n | theta_s) for each posterior sample s, (S, N)
        log_lik = log_likelihood(
            self.model, self.posterior_samples, X, y, self.max_components
        )['obs']

        # average the likelihood (not the log likelihood) over posterior samples
        log_pred = logsumexp(log_lik, axis=0) - jnp.log(log_lik.shape[0])  # (N,)

        return -log_pred.mean()