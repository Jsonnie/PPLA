# PPLA

Research code and experimental results for PPLA.

## Project layout

`datasets.py` loads and preprocesses data. `model.py` contains model components. `run_experiments.py` is the experiment entry point. `plot_fig.py` produces the sensitivity figure. `results/` contains the supplied results and figure.

## Requirements

Python with NumPy, pandas, PyTorch and Matplotlib. A Parquet engine such as PyArrow is needed for KuaiRec. The experiment script uses CUDA. Dependency versions were not specified in the supplied project.

## Data and paths

The datasets and caches are not included. `datasets.py` defaults to machine-specific paths under `/root/autodl-tmp/PPLA_datasets` and `/root/autodl-tmp/PPLA_code/cache`. Update the loader paths for your environment and provide the expected MicroLens-100K or KuaiRec data before running. `plot_fig.py` also writes to a hard-coded path; update it as needed.

## Running experiments

Choose `microlens` or `kuairec` and an available GPU index. For example, after preparing the data and paths:

`python run_experiments.py --dataset microlens --gpu 0 --out results/microlens_new.json`

The supplied results are in `results/`. This publication preserves the source as supplied; the environment and reproduction have not been verified here.
