"""
Compare models on one dataset over a range of training set sizes, e.g.

python experiment.py --dataset piecewise --noise discontinuous --repeats 3 --save-models

Results are saved in experiments/<datetime>/
"""
import csv
import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg") # plots are saved, never shown

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import random
from numpyro.infer import NUTS
from sklearn.preprocessing import StandardScaler

from utils.datasets.datasets import Mcycle, Synthetic1D
from utils.helpers.data import train_test_split
from utils.helpers.eval import (
    calculate_all_metrics,
    calculate_interval_metrics,
    calculate_sampler_diagnostics,
)
from utils.helpers.plotting import (
    get_cluster_colours,
    plot_one_d_cluster_lines,
    plot_one_d_clusters,
    plot_one_d_predictions,
)
from utils.models.dp_glm import DPGLM
from utils.models.gaussian_process import GaussianProcess, squared_exponential_kernel
from utils.models.logistic_stickbreaking import LogisticStickbreakRegression
from utils.parsers.experiment_parser import parse_experiment_args, resolve_train_sizes

EXPERIMENTS_DIR = Path(__file__).parent / "experiments"

CSV_COLUMNS = [
    "model", "dataset", "noise", "N", "n_train", "n_test", "repeat", "seed",
    "log_loss", "rmse", "mae",
    "coverage_95", "width_95",
    "coverage_95_low_noise", "width_95_low_noise",
    "coverage_95_high_noise", "width_95_high_noise",
    "fit_seconds", "divergences", "max_rhat"
]


def build_dataset(args, function_key, sample_key) -> dict:
    if args.dataset == "mcycle":
        return Mcycle().data
    return Synthetic1D(
        N=args.N,
        mean=args.dataset,
        noise=args.noise,
        function_key=function_key,
        sample_key=sample_key,
        pieces=args.pieces,
        noise_sd=args.noise_sd,
        noise_ratio=args.noise_ratio
    ).data


def build_model(name, max_components, rng_key, pred_key):
    if name == "gaussian-process":
        return GaussianProcess(
            kernel=squared_exponential_kernel,
            sampler_kernel=NUTS,
            rng_key=rng_key,
            pred_key=pred_key
        )
    mixtures = {
        "logistic-stick-breaking": LogisticStickbreakRegression,
        "dp-glm": DPGLM
    }
    return mixtures[name](
        sampler_kernel=NUTS,
        max_components=max_components,
        rng_key=rng_key,
        pred_key=pred_key
    )


def scale(scaler, values):
    return jnp.array(scaler.transform(np.asarray(values).reshape(-1, 1)).ravel())


def unscale(scaler, values):
    """
    Back to original units, for an array of any shape
    """
    return np.asarray(values) * scaler.scale_[0] + scaler.mean_[0]


def save_data(path, data, train_idx, test_idx):
    """
    train_order is the position in the training pool: a point is in the training set of
    size n if train_order < n. It is blank for test points
    """
    df = pd.DataFrame({"X": np.asarray(data["X"]), "y": np.asarray(data["y"])})
    df["split"] = "train"
    df.loc[test_idx, "split"] = "test"
    df["train_order"] = pd.Series(np.arange(len(train_idx)), index=train_idx, dtype="Int64")
    for name, values in data.get("info", {}).items():
        df[name] = np.asarray(values)
    df.to_csv(path, index=False)


def save_plots(model, plots_dir, file_stem, title, X_new, train, test, X_scaler, y_scaler):
    X_train, y_train = train
    X_test, y_test = test
    X_all = np.concatenate([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    X_new_scaled = scale(X_scaler, X_new)
    predictions = unscale(y_scaler, model.predict(X_new_scaled)["obs"])

    plot_one_d_predictions(
        X=X_all, y=y_all, X_pred=X_new, predictions=predictions,
        title=title, save_path=plots_dir / f"{file_stem}_predictions.png"
    )
    if isinstance(model, GaussianProcess):
        return

    mu, eta = model.cluster_predictions(X_new_scaled)
    cluster_probs = model.cluster_probs(scale(X_scaler, X_all))
    colours = get_cluster_colours(cluster_probs.argmax(axis=-1), model.max_components)
    plot_one_d_clusters(
        X=X_all, y=y_all, X_pred=X_new, predictions=predictions,
        cluster_probs=cluster_probs, eta=eta, colours=colours,
        is_test=np.arange(len(X_all)) >= len(X_train),
        title=title, save_path=plots_dir / f"{file_stem}_clusters.png"
    )
    plot_one_d_cluster_lines(
        X=X_all, y=y_all, X_pred=X_new, predictions=predictions,
        mu=unscale(y_scaler, mu), eta=eta, colours=colours,
        title=title, save_path=plots_dir / f"{file_stem}_cluster_lines.png"
    )


def main():
    args = parse_experiment_args()
    dataset_name = args.dataset if args.noise is None else f"{args.dataset}-{args.noise}"

    # the same function is used in every repeat, with new data and a new split each time
    function_key, repeats_key = random.split(random.PRNGKey(args.seed))
    repeats = []
    for repeat in range(args.repeats):
        sample_key, split_key, rng_key, pred_key = random.split(
            random.fold_in(repeats_key, repeat), 4
        )
        data = build_dataset(args, function_key, sample_key)
        # split the row numbers, so we can look up everything else about each point
        rows = jnp.arange(data["X"].shape[0])
        train_idx, test_idx, _, _ = train_test_split(rows, rows, args.test_share, split_key)
        if len(test_idx) == 0:
            raise SystemExit("No test points, so increase --N or --test-share")
        repeats.append((data, np.asarray(train_idx), np.asarray(test_idx), rng_key, pred_key))
    train_sizes = resolve_train_sizes(args.train_sizes, pool_size=len(repeats[0][1]))

    ## set up the output folder
    run_dir = EXPERIMENTS_DIR / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True) # fails rather than mixing results if it already exists
    plots_dir, data_dir, models_dir = run_dir / "plots", run_dir / "data", run_dir / "models"
    plots_dir.mkdir()
    data_dir.mkdir()
    if args.save_models:
        models_dir.mkdir()
    with open(run_dir / "args.json", "w") as f:
        json.dump(vars(args) | {"train_sizes": train_sizes}, f, indent=4)
    with open(run_dir / "metrics.csv", "w", newline="") as f:
        csv.DictWriter(f, CSV_COLUMNS).writeheader()
    print(f"Saving to {run_dir}")

    total = len(repeats) * len(train_sizes) * len(args.models)
    done = 0
    for repeat, (data, train_idx, test_idx, rng_key, pred_key) in enumerate(repeats):
        save_data(data_dir / f"repeat{repeat}.csv", data, train_idx, test_idx)
        X, y = np.asarray(data["X"]), np.asarray(data["y"])
        X_new = np.linspace(X.min(), X.max(), 200)
        # true noise is only known, and only worth splitting on, for varying synthetic noise
        varying_noise = args.noise in ("continuous", "discontinuous")
        test_noise_sd = np.asarray(data["info"]["true_sd"])[test_idx] if varying_noise else None

        for n in train_sizes:
            ## the training pool is already shuffled, so each training set contains the last
            idx = train_idx[:n]
            X_scaler = StandardScaler().fit(X[idx].reshape(-1, 1))
            y_scaler = StandardScaler().fit(y[idx].reshape(-1, 1))
            X_train, y_train = scale(X_scaler, X[idx]), scale(y_scaler, y[idx])
            X_test, y_test = scale(X_scaler, X[test_idx]), scale(y_scaler, y[test_idx])
            y_std = float(y_scaler.scale_[0])

            for model_name in args.models:
                done += 1
                title = f"{model_name}, {dataset_name}, n = {n}, repeat {repeat}"
                print(f"[{done}/{total}] {title}")
                model = build_model(model_name, args.max_components, rng_key, pred_key)

                # otherwise later repeats reuse compiled code and look faster to fit
                jax.clear_caches()
                start = time.perf_counter()
                model.fit(X=X_train, y=y_train)
                jax.block_until_ready(model.posterior_samples)
                fit_seconds = time.perf_counter() - start

                row = {
                    "model": model_name,
                    "dataset": args.dataset,
                    "noise": args.noise,
                    "N": len(X),
                    "n_train": n,
                    "n_test": len(test_idx),
                    "repeat": repeat,
                    "seed": args.seed,
                    "fit_seconds": fit_seconds
                }
                row |= calculate_all_metrics(
                    X_test, y_test, model.conditional_mean(X_test).mean(axis=0), model, y_std
                )
                row |= calculate_interval_metrics(
                    y_test, model.predict(X_test)["obs"], y_std, test_noise_sd
                )
                row |= calculate_sampler_diagnostics(model, X_test)
                # write as we go, so an interrupted run keeps its results
                with open(run_dir / "metrics.csv", "a", newline="") as f:
                    csv.DictWriter(f, CSV_COLUMNS).writerow(row)

                file_stem = f"{model_name}_{dataset_name}_n{n}_r{repeat}"
                if args.save_models:
                    with open(models_dir / f"{file_stem}.pkl", "wb") as f:
                        pickle.dump(
                            {"model": model, "X_scaler": X_scaler, "y_scaler": y_scaler}, f
                        )
                save_plots(
                    model, plots_dir, file_stem, title, X_new,
                    train=(X[idx], y[idx]), test=(X[test_idx], y[test_idx]),
                    X_scaler=X_scaler, y_scaler=y_scaler
                )

    print(f"Finished. Results are in {run_dir}")


if __name__ == "__main__":
    main()
