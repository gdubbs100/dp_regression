import argparse

from utils.datasets.datasets import Synthetic1D
from utils.parsers.parser import MODEL_ARGS

DEFAULT_TRAIN_SIZES = [20, 50, 100, 200, 400]

# defaults for arguments that only apply to synthetic data. The parser leaves these as
# None, so we can tell when one is passed with a real dataset
SYNTHETIC_DEFAULTS = {
    "noise": "constant",
    "N": 500,
    "pieces": 3,
    "noise_sd": 0.2,
    "noise_ratio": 5.0
}

def parse_experiment_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare models on one dataset over a range of training set sizes",
        allow_abbrev=False
    )
    parser.add_argument("--dataset", choices=[*Synthetic1D.MEANS, "mcycle"], required=True)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_ARGS), default=list(MODEL_ARGS))
    parser.add_argument(
        "--train-sizes", type=int, nargs="+",
        help=f"default: {DEFAULT_TRAIN_SIZES}, without any too large for the dataset"
    )
    parser.add_argument("--test-share", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--repeats", type=int, default=1,
        help="number of times to redraw the data and split (default: 1)"
    )
    parser.add_argument("--max-components", type=int, default=10, help="mixture models only")
    parser.add_argument("--save-models", action="store_true")

    synthetic = parser.add_argument_group("synthetic datasets only")
    synthetic.add_argument(
        "--noise", choices=Synthetic1D.NOISES, help="how noise sd varies with x (default: constant)"
    )
    synthetic.add_argument("--N", type=int, help="total points, including test (default: 500)")
    synthetic.add_argument("--pieces", type=int, help="pieces in the piecewise mean (default: 3)")
    synthetic.add_argument("--noise-sd", type=float, help="root mean square noise sd (default: 0.2)")
    synthetic.add_argument(
        "--noise-ratio", type=float,
        help="largest noise sd / smallest, if noise isn't constant (default: 5)"
    )
    args = parser.parse_args(argv)

    for name, default in SYNTHETIC_DEFAULTS.items():
        flag = "--" + name.replace("_", "-")
        value = getattr(args, name)
        if args.dataset == "mcycle":
            if value is not None:
                parser.error(f"{flag} can't be used with mcycle")
        elif value is None:
            setattr(args, name, default)
        elif name != "noise" and value <= 0:
            parser.error(f"{flag} must be positive")

    if not 0 < args.test_share < 1:
        parser.error("--test-share must be between 0 and 1")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.max_components < 2:
        parser.error("--max-components must be at least 2")
    if args.train_sizes is not None:
        if min(args.train_sizes) < 2:
            parser.error("--train-sizes must be at least 2")
        args.train_sizes = sorted(set(args.train_sizes))
    args.models = list(dict.fromkeys(args.models)) # drop duplicates, keep order
    return args

def resolve_train_sizes(train_sizes: list[int] | None, pool_size: int) -> list[int]:
    """
    Check requested sizes fit in the training pool, or pick the default sizes that do
    """
    if train_sizes is None:
        train_sizes = [n for n in DEFAULT_TRAIN_SIZES if n <= pool_size]
        if not train_sizes:
            raise SystemExit(f"Only {pool_size} training points, so --train-sizes must be given")
    elif max(train_sizes) > pool_size:
        raise SystemExit(
            f"--train-sizes includes {max(train_sizes)}, but only {pool_size} points "
            "are left for training after holding out the test set"
        )
    return train_sizes
