import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
from .benchmark import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--device", choices=["cpu"], default="cpu")
    a = p.parse_args()
    run(a.config, a.device)


if __name__ == "__main__":
    main()
