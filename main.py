from utils.parsers.parser import parse_args
from utils.models.logistic_stickbreaking import LogisticStickbreakRegression
from utils.helpers.plotting import (
    get_cluster_styles,
    plot_one_d_cluster_lines,
    plot_one_d_clusters,
    plot_one_d_predictions,
)
from utils.datasets.datasets import OneDPiecewiseLinear, Mcycle
from utils.helpers.data import train_test_split
from numpyro.infer import NUTS

import jax.numpy as jnp
from jax import random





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
            kernel = NUTS,
            max_components=10,
            rng_key=rng_key,
            pred_key=pred_key
        )
    elif args.model == "dp-glm":
        raise NotImplementedError
    else:
        raise ValueError("Model required")

    ## get the data
    X = data['X']
    y = data['y']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_share, split_key)
    print(X_train.shape, y_train.shape)
    X_mean = X_train.mean()
    X_std = X_train.std()
    y_mean = y_train.mean()
    y_std = y_train.std()
    X_train = (X_train-X_mean)/X_std
    X_test = (X_test - X_mean)/X_std
    y_train = (y_train - y_mean)/y_std
    y_test = (y_test - y_mean)/y_std

    ## fit the model
    model.fit(X=jnp.array(X_train), y=jnp.array(y_train))
    print(model.sampler.print_summary())
    X_new = jnp.linspace(X.min(), X.max(), 50)
    predictions = model.predict(X=(X_new - X_mean)/X_std)

    y_pred = predictions["obs"]
    # eta = predictions["eta"]
    print(
        "train log loss", model.log_loss(jnp.array(X_train), jnp.array(y_train))
    )
    print(
        "test log loss", model.log_loss(jnp.array(X_test), jnp.array(y_test))
    )
    plot_one_d_predictions(
        X=jnp.array(X), 
        y=jnp.array(y), 
        X_pred=X_new, 
        predictions=(y_pred*y_std + y_mean)
    )

    ## cluster plots
    mu, eta = model.cluster_predictions((X_new - X_mean)/X_std)
    cluster_probs = model.cluster_probs(
        jnp.array((X - X_mean)/X_std), None
    )
    labels = cluster_probs.argmax(axis=-1)
    styles = get_cluster_styles(labels, model.max_components)

    # plot_one_d_cluster_lines(
    #     X=jnp.array(X),
    #     y=jnp.array(y),
    #     X_pred=X_new,
    #     predictions=(y_pred*y_std + y_mean),
    #     mu=(mu*y_std + y_mean),
    #     eta=eta,
    #     styles=styles
    # )
    plot_one_d_clusters(
        X=jnp.array(X),
        y=jnp.array(y),
        X_pred=X_new,
        predictions=(y_pred*y_std + y_mean),
        cluster_probs=cluster_probs,
        styles=styles
    )

    
