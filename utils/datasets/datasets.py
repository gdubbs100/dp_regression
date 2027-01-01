import jax
import jax.numpy as jnp
import statsmodels.api as sm
import matplotlib.pyplot as plt

from jax import random

from abc import ABC, abstractmethod

class Dataset(ABC):

    @abstractmethod
    def _build(self) -> any:
        """
        Creates a dataset
        """

    @abstractmethod
    def plot(self) -> None:
        """
        plot the data
        """
class SineWave(Dataset):
    ## TODO: setup to include phase and amplitude params etc

    def __init__(self, N: int, rng_key: jax.Array):
        
        self.N = N
        self.rng_key = rng_key
        self.data = self._build()

    def _build(self):
        X = jnp.sin(jnp.linspace(-1, 1, self.N))
        y = X + random.uniform(self.rng_key, shape = (self.N,))
        return {
            'X': X,
            'y': y
        }

    def plot(self):
        plt.title(f"SineWave Dataset")
        plt.scatter(x=self.data['X'], y=self.data['y'])
        plt.show()

class Mcycle(Dataset):

    def __init__(self):
        self.data = self._build()


    def _build(self):
        mcycle = sm.datasets.get_rdataset("mcycle", "MASS").data
        return {
            'X': jnp.array(mcycle['times'].to_numpy()),
            'y': jnp.array(mcycle['accel'].to_numpy())
        }

    def plot(self):
        plt.title(f"Mcycle dataset")
        plt.scatter(x=self.data['X'], y=self.data['y'])
        plt.show()

class OneDPiecewiseLinear(Dataset):

    def __init__(
            self, 
            N: int, 
            pieces: int, 
            rng_key: int
        ):
        self.N = N
        self.pieces = pieces
        self.rng_key = rng_key
        self.data = self._build()

    def _build(self) -> dict:
        keys = random.split(self.rng_key, 3)
        X = jnp.arange(0, self.pieces*self.N) / (self.pieces*self.N)
        coefficients = random.normal(
            keys[0],
            shape = (self.pieces,)
        )
        intercepts = random.normal(
            keys[1],
            shape=(self.pieces,)
        )
        y = jnp.hstack(
            [random.uniform(random.fold_in(keys[2], p), shape = (self.N,)) \
            + intercepts[p] \
            + coefficients[p] * X[p*self.N:(p+1)*self.N]
             for p in range(self.pieces)]
        )

        return {
            'X': X, 
            'y': y, 
            'info': {
                'coefficients': coefficients, 
                'intercepts': intercepts
            }
        }

    def plot(self):
        plt.title(f"One Dimensional Piecewise Linear (Num pieces: {self.pieces})")
        plt.scatter(x=self.data['X'], y=self.data['y'])
        plt.show()
        
class Synthetic1D(Dataset):
    """
    Mean function (smooth or piecewise linear) plus zero-mean Gaussian noise, for x in [0, 1]

    The mean has unit sd and the noise has RMS sd equal to noise_sd whichever options
    are chosen, so datasets differ in shape rather than in overall signal to noise
    """

    MEANS = ("smooth", "piecewise")
    NOISES = ("constant", "continuous", "discontinuous")

    def __init__(
            self,
            N: int,
            mean: str,
            noise: str,
            function_key: jax.Array,
            sample_key: jax.Array,
            pieces: int = 3,
            noise_sd: float = 0.2,
            noise_ratio: float = 5.0
        ):
        """
        function_key sets the piecewise slopes and intercepts, sample_key sets the x
        locations and the noise. Fix function_key to redraw data from the same function

        noise_ratio is the largest noise sd divided by the smallest (unused if constant)
        """
        if mean not in self.MEANS:
            raise ValueError(f"mean must be one of {self.MEANS}")
        if noise not in self.NOISES:
            raise ValueError(f"noise must be one of {self.NOISES}")
        self.N = N
        self.mean = mean
        self.noise = noise
        self.function_key = function_key
        self.sample_key = sample_key
        self.pieces = pieces
        self.noise_sd = noise_sd
        self.noise_ratio = noise_ratio
        self.data = self._build()

    def _raw_mean(self, x):
        if self.mean == "smooth":
            return jnp.sin(2 * jnp.pi * x)

        intercept_key, slope_key = random.split(self.function_key)
        # intercepts are the value at the left edge of each piece. Slopes are scaled so
        # the change along a piece is as large as the jumps between pieces
        intercepts = random.normal(intercept_key, shape=(self.pieces,))
        slopes = self.pieces * random.normal(slope_key, shape=(self.pieces,))
        p = jnp.clip(jnp.floor(x * self.pieces).astype(int), 0, self.pieces - 1)
        return intercepts[p] + slopes[p] * (x - p / self.pieces)

    def _raw_sd(self, x):
        if self.noise == "constant":
            return jnp.ones_like(x)
        if self.noise == "continuous":
            return self.noise_ratio ** x
        return jnp.where(x < 0.5, 1.0, self.noise_ratio)

    def _build(self) -> dict:
        x_key, noise_key = random.split(self.sample_key)
        X = random.uniform(x_key, shape=(self.N,))

        # scale using a dense grid, so the function doesn't depend on the sampled x
        grid = (jnp.arange(10_000) + 0.5) / 10_000
        raw_mean = self._raw_mean(grid)
        true_mean = (self._raw_mean(X) - raw_mean.mean()) / raw_mean.std()
        true_sd = self.noise_sd * self._raw_sd(X) / jnp.sqrt(jnp.mean(self._raw_sd(grid)**2))

        return {
            'X': X,
            'y': true_mean + true_sd * random.normal(noise_key, shape=(self.N,)),
            'info': {
                'true_mean': true_mean,
                'true_sd': true_sd
            }
        }

    def plot(self):
        plt.title(f"Synthetic 1D ({self.mean} mean, {self.noise} noise)")
        plt.scatter(x=self.data['X'], y=self.data['y'])
        plt.show()


if __name__=="__main__":
    pass
    # ds = OneDPiecewiseLinear(20, 5, random.key(0))
    # ds.plot()