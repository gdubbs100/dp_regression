from utils.parsers.parser import parse_args
from utils.models.logistic_stickbreaking import LogisticStickbreakRegression
from utils.models.gaussian_process import (
    GaussianProcess, 
    squared_exponential_kernel
)
from utils.models.dp_glm import DPGLM
from utils.helpers.plotting import (
    get_cluster_colours,
    plot_one_d_clusters,
    plot_one_d_predictions,
)
from utils.helpers.eval import calculate_all_metrics, calculate_sklearn_metrics
from utils.datasets.datasets import OneDPiecewiseLinear, Mcycle
from utils.helpers.data import train_test_split
from numpyro.infer import NUTS

import jax.numpy as jnp
from jax import random

from sklearn.preprocessing import StandardScaler





if __name__ == "__main__":
    args = parse_args()
    rng_key = random.PRNGKey(args.seed)
    rng_key, pred_key = random.split(rng_key)
    rng_key, split_key = random.split(rng_key)
    test_share = args.test_share

    if args.dataset == "piecewise-linear":
        data = OneDPiecewiseLinear(N = args.N, pieces=args.pieces, rng_key=rng_key).data

    elif args.dataset=="mcycle":
        data = Mcycle().data
    else:
        raise ValueError("Dataset required")

    if args.model == "logistic-stick-breaking":
        model = LogisticStickbreakRegression(
            sampler_kernel = NUTS,
            max_components=10,
            rng_key=rng_key,
            pred_key=pred_key
        )
    elif args.model == "dp-glm":
        model = DPGLM(
            sampler_kernel = NUTS,
            max_components=10,
            rng_key=rng_key,
            pred_key=pred_key
        )
    elif args.model == "gaussian-process":
        model = GaussianProcess(
            kernel = squared_exponential_kernel,
            sampler_kernel = NUTS,
            rng_key=rng_key,
            pred_key=pred_key
        )
    else:
        raise ValueError("Model required")

    ## get the data
    X = data['X']
    y = data['y']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_share, split_key)
    print(X_train.shape, y_train.shape)

    ## scale inputs
    X_scaler = StandardScaler()
    y_scaler = StandardScaler()
    # breakpoint()

    def tidy_fit_transform(scaler, data):
        return scaler.fit_transform(data.reshape(-1,1)).ravel()
    
    def tidy_transform(scaler, data):
        return scaler.transform(data.reshape(-1, 1)).ravel()
    
    X_train = tidy_fit_transform(X_scaler, X_train)
    y_train = tidy_fit_transform(y_scaler, y_train)
    X_test = tidy_transform(X_scaler, X_test)
    y_test = tidy_transform(y_scaler, y_test)

    ## fit the model
    model.fit(X=jnp.array(X_train), y=jnp.array(y_train))
    print(model.sampler.print_summary())
    if args.model == "gaussian-process":
        means, _, y_test_pred = model.predict(
            X_train = X_train,
            y_train = y_train,
            X_test = X_test
        )
    else:
        test_predictions = model.predict(X = X_test)
        y_test_pred = test_predictions["obs"]
    if args.model == "gaussian-process":
        print(calculate_sklearn_metrics(
            y_test, means.mean(axis=0), y_std=y_scaler.scale_[0]
        ))
    else:
        print(
            calculate_all_metrics(
                X_test, y_test, y_test_pred.mean(axis=0), 
                model, y_std=y_scaler.scale_[0])
            )
    ## for plotting
    X_new = jnp.linspace(X.min(), X.max(), 50)
    if args.model == "gaussian-process":
        means, _, y_pred = model.predict(
            X_train = X_train,
            y_train = y_train,
            X_test = tidy_transform(X_scaler, X_new)
        )

    else:
        predictions = model.predict(X=tidy_transform(X_scaler, X_new))
        y_pred = predictions["obs"]

    plot_one_d_predictions(
        X=jnp.array(X), 
        y=jnp.array(y), 
        X_pred=X_new, 
        predictions=y_scaler.inverse_transform(y_pred)
    )

    if args.model != "gaussian-process":
        ## cluster plots
        mu, eta = model.cluster_predictions(tidy_transform(X_scaler, X_new))
        # train points then test points, so we know which is which
        X_all = jnp.concatenate([X_train, X_test])
        y_all = jnp.concatenate([y_train, y_test])
        is_test = jnp.arange(X_all.shape[0]) >= X_train.shape[0]
        cluster_probs = model.cluster_probs(X_all, None)
        labels = cluster_probs.argmax(axis=-1)
        colours = get_cluster_colours(labels, model.max_components)

        plot_one_d_clusters(
            X=X_scaler.inverse_transform(X_all.reshape(-1, 1)).ravel(),
            y=y_scaler.inverse_transform(y_all.reshape(-1, 1)).ravel(),
            X_pred=X_new,
            predictions=y_scaler.inverse_transform(y_pred),
            cluster_probs=cluster_probs,
            eta=eta,
            colours=colours,
            is_test=is_test
        )
    

    
