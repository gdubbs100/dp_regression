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
        

if __name__=="__main__":
    pass
    # ds = OneDPiecewiseLinear(20, 5, random.key(0))
    # ds.plot()