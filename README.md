# PPLA: Dual-Timescale Personalized Projection on a Shared Video Manifold for Short-Video Recommendation

Research code and experimental results for PPLA.

**Paper:** [Read or download the PDF](PPLA_TMM_rewritten.pdf) · Weizhi Nie, Xinghan Li, Rihao Chang, and Weijie Wang

## Motivation

Short-video recommendation must preserve reusable video content while modeling stable group preferences and rapidly changing individual intent. PPLA treats personalization as view selection followed by local anchor movement: users can judge the same video differently without reshaping the shared content representation.

![Motivation for dual-timescale personalized projection](figures/motivation_projection_v4.jpg)

*A shared video manifold is viewed through group-specific subspaces; recent history moves an anchor within each view.*

## Framework

PPLA keeps multimodal video features on a shared content manifold. Long-term history produces soft routing weights over group-specific low-rank projection subspaces, while recent history shifts bounded dynamic anchors inside those subspaces. Candidate videos are ranked using a soft log-mixture of group-specific quadratic projection energies.

![PPLA framework](figures/framework_projection_v4.jpg)

*The framework separates stable group views from short-term anchor movement.*

## Paper-reported results

The paper reports improvements of 11.85% in HR@10 and 9.72% in NDCG@10 on MicroLens-100K, and 6.59% in MRR@10 on KuaiRec Large against strong sequential and multimodal baselines. These results are reported in the paper and have not been independently verified here.

### Hyperparameter sensitivity

![Hyperparameter sensitivity](figures/hyperparam_sensitivity.png)

### KuaiRec ranking cases

![KuaiRec history ranking case](figures/kuairec_history_ranking_case.png)

![KuaiRec group ranking case](figures/kuairec_group_ranking_case.png)



## Project layout

`datasets.py` loads and preprocesses data. `model.py` contains model components. `run_experiments.py` is the experiment entry point. `plot_fig.py` produces the sensitivity figure. `results/` contains the supplied results and figure. `PPLA_TMM_rewritten.pdf` is the paper; `figures/` contains its illustrations.

## Requirements

Python with NumPy, pandas, PyTorch and Matplotlib. A Parquet engine such as PyArrow is needed for KuaiRec. The experiment script uses CUDA. Dependency versions were not specified in the supplied project.

## Data and paths

The datasets and caches are not included. `datasets.py` defaults to machine-specific paths under `/root/autodl-tmp/PPLA_datasets` and `/root/autodl-tmp/PPLA_code/cache`. Update the loader paths for your environment and provide the expected MicroLens-100K or KuaiRec data before running. `plot_fig.py` also writes to a hard-coded path; update it as needed.

## Running experiments

Choose `microlens` or `kuairec` and an available GPU index. For example, after preparing the data and paths:

`python run_experiments.py --dataset microlens --gpu 0 --out results/microlens_new.json`

The supplied results are in `results/`. This publication preserves the source as supplied; the environment and reproduction have not been verified here.
