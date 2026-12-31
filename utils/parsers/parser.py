import argparse

def add_piecewise_args(parser):
    parser.add_argument("--N", type=int, default=100)
    parser.add_argument("--pieces", type=int, default=3)

def add_mcycle_args(parser):
    pass

def add_dp_glm_args(parser):
    pass

def add_lsb_args(parser):
    pass

def add_sine_wave_args(parser):
    parser.add_argument("--N", type=int, default=100)

def add_gp_args(parser):
    pass

DATASET_ARGS = {
    "piecewise-linear": add_piecewise_args, 
    "mcycle": add_mcycle_args,
    "sine-wave": add_sine_wave_args
}
MODEL_ARGS = {
    "logistic-stick-breaking": add_lsb_args, 
    "gaussian-process": add_gp_args,
    "dp-glm": add_dp_glm_args
}

def parse_args(argv=None) -> argparse.Namespace:
    base = argparse.ArgumentParser(add_help = False, allow_abbrev=False)
    base.add_argument("--dataset", choices = DATASET_ARGS, required=True)
    base.add_argument("--model", choices=MODEL_ARGS, required=True)
    base.add_argument("--seed", type=int, default=0)
    base.add_argument("--test-share", type=float, default=0.2)

    known, _ = base.parse_known_args(argv)

    parser = argparse.ArgumentParser(
        description="Parser for main.py",
        parents=[base]
    )
    DATASET_ARGS[known.dataset](parser.add_argument_group(f"{known.dataset} dataset"))
    MODEL_ARGS[known.model](parser.add_argument_group(f"{known.model} model"))
    return parser.parse_args(argv)
    
