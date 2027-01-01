import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp

import numpyro as numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, Predictive, log_likelihood

def stable_logistic_stickbreak(z):
    """
    Calculates stickbreaking in a numerically stable manner
    """
    batch_pad = [[0,0]] * (z.ndim - 1)
    log_v = jax.nn.log_sigmoid(z) # log v_k
    log_1mv = jax.nn.log_sigmoid(-z) # log(1 - v_k)

    # log v for evrey component. Last term takes rest of the stick (v_K = 1, log 1 = 0)
    log_v_full = jnp.pad(log_v, batch_pad + [[0, 1]], constant_values = 0.)

    # sum over j < k of log(1 - v_j) with an empty sum (0) for k = 1
    log_remaining = jnp.pad(jnp.cumsum(log_1mv, -1), batch_pad + [[1, 0]], constant_values = 0.)

    return log_v_full + log_remaining

class LogisticStickbreakRegression:

    def __init__(self, sampler_kernel, max_components: int, rng_key: int, pred_key: int):
        self.sampler_kernel = sampler_kernel
        self.posterior_samples = None
        self.max_components = max_components
        self.rng_key = rng_key
        self.pred_key = pred_key
        

    def fit(self, X: jnp.array, y: jnp.array):
        intercept = jnp.ones((X.shape[0],))
        X = jnp.column_stack([intercept, X])

        sampler_kernel = self.sampler_kernel(
            self.model, 
            max_tree_depth=10, 
            target_accept_prob = 0.8
        )
        self.sampler = MCMC(sampler_kernel, num_samples = 500, num_warmup = 500)
        self.sampler.run(self.rng_key, X, y, self.max_components)
        self.posterior_samples = self.sampler.get_samples()

    def model(self, X, y, K):
        # ensure at least 2 dim while maintaining batch dim
        X = (X[..., None] if X.ndim == 1 else X)
        N = X.shape[0]
        P = X.shape[1]

        with numpyro.plate('mixture_weights', K - 1):
            lsb_betas = numpyro.sample('lsb_betas', dist.Normal(0., 1.).expand([P]).to_event(1))  # (K-1, P)

        z = X @ lsb_betas.T   # (N, P) @ (P, K-1) → (N, K-1)
        log_eta = stable_logistic_stickbreak(z)
        numpyro.deterministic('eta', jnp.exp(log_eta))

        with numpyro.plate('components', K):
            main_betas = numpyro.sample('main_betas', dist.Normal(0., 1.).expand([P]).to_event(1))  # (K, P)
            sigma = numpyro.sample('sigma', dist.Gamma(5, 10))                                # (K,)

        mu = X @ main_betas.T   # (N, P+1) @ (P+1, K) → (N, K)

        with numpyro.plate('data', N):
            numpyro.sample(
                'obs',
                dist.MixtureSameFamily(
                    mixing_distribution = dist.Categorical(logits = log_eta),
                    component_distribution = dist.Normal(mu, sigma)
                ),
                obs = y,
            )

    def predict(self, X):
        assert self.posterior_samples is not None, "You need to call fit before predict"
        predictive = Predictive(
            self.model, 
            posterior_samples=self.posterior_samples
        )

        ## create design mat
        intercept = jnp.ones((X.shape[0],))
        X = jnp.column_stack([intercept, X])

        predictions = predictive(
            self.pred_key, X, None, self.max_components
        )

        return predictions

    def cluster_predictions(self, X):
        """
        Regression line and probability of every cluster at X, for each posterior sample

        Returns mu and eta, both (S, N, K)
        """
        assert self.posterior_samples is not None, "You need to call fit before cluster_predictions"

        ## create design mat
        intercept = jnp.ones((X.shape[0],))
        X = jnp.column_stack([intercept, X])

        mu = jnp.einsum('np,skp->snk', X, self.posterior_samples['main_betas'])
        z = jnp.einsum('np,skp->snk', X, self.posterior_samples['lsb_betas'])
        return mu, jnp.exp(stable_logistic_stickbreak(z))

    def conditional_mean(self, X):
        """
        E[y | X] for each posterior sample, averaging over clusters, (S, N)
        """
        mu, eta = self.cluster_predictions(X)
        return (mu * eta).sum(axis=-1)

    def cluster_probs(self, X, y=None):
        """
        Probability that each point belongs to each cluster, (N, K)

        p(z = k | x, y) if y is given, otherwise p(z = k | x)
        """
        mu, eta = self.cluster_predictions(X)
        if y is None:
            return eta.mean(axis=0)

        sigma = self.posterior_samples['sigma'][:, None, :]  # (S, 1, K)
        log_joint = jnp.log(eta) + dist.Normal(mu, sigma).log_prob(y[None, :, None])

        # normalise over clusters within each sample, then average over samples
        return jax.nn.softmax(log_joint, axis=-1).mean(axis=0)

    def log_loss(self, X, y):
        """
        Mean negative log posterior predictive density of y given X (lower is better)
        """
        assert self.posterior_samples is not None, "You need to call fit before log_loss"

        ## create design mat
        intercept = jnp.ones((X.shape[0],))
        X = jnp.column_stack([intercept, X])

        # log p(y_n | theta_s) for each posterior sample s, (S, N)
        log_lik = log_likelihood(
            self.model, self.posterior_samples, X, y, self.max_components
        )['obs']

        # average the likelihood (not the log likelihood) over posterior samples
        log_pred = logsumexp(log_lik, axis=0) - jnp.log(log_lik.shape[0])  # (N,)

        return -log_pred.mean()

