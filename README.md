# HNSW-CS-328

Learning graph construction for Approximate Nearest Neighbor (ANN) search with HNSW using data-driven parameter optimization.

## Project Goal

Automatically learn effective HNSW parameters:

- M
- efConstruction
- efSearch

to improve Recall@k while controlling latency, build time, and memory footprint.

## Implemented Pipeline

1. Dataset preparation (synthetic or file-based)
2. Exact KNN ground-truth generation using brute-force nearest neighbors
3. HNSW index construction and querying via hnswlib
4. Metric evaluation: recall, latency, build time, memory
5. Bayesian optimization via Optuna (TPE sampler)
6. Multi-objective Optuna optimization (recall, latency, build time, memory)
7. Automatic ranked Pareto report generation
8. Parameter sweep experiments
9. Visualization and Pareto frontier plotting
10. Default vs learned configuration comparison
11. Final report summary generation

## Repository Structure
```text
project/
├── artifacts/
│   ├── synthetic/
│   └── current_*/
├── configs/
│   └── default.yaml
├── data/
│   └── benchmarks/
│       ├── glove100/
│       └── sift1m/
├── src/
│   ├── dataset_loader.py
│   ├── exact_knn.py
│   ├── hnsw_index.py
│   ├── evaluation.py
│   ├── optimization.py
│   ├── experiments.py
│   └── visualization.py
├── tests/
│   ├── test_evaluation.py
│   ├── test_exact_knn.py
│   └── test_optimization.py
├── results/
├── plots/
├── main.py
└── requirements.txt
```
## Setup

### Option A: venv

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Option B: conda

```bash
conda create -n hnsw-opt python=3.10 -y
conda activate hnsw-opt
pip install -r requirements.txt
```

## Run

```bash
python main.py --config configs/default.yaml
```

## Streamlit Web App

Launch the interactive dashboard:

```bash
streamlit run app.py
```

The app automatically discovers run outputs in:

- `artifacts/current_*/`
- `artifacts/synthetic/`
- workspace-level `results/` and `plots/` (if present)

### Streamlit Deployment

1. Push this project to GitHub.
2. Open Streamlit Community Cloud.
3. Create a new app and select this repository.
4. Set the entrypoint to `app.py`.
5. Keep dependencies in `requirements.txt`.

## Test

```bash
python -m unittest discover -s tests -v
```

## Configuration

Edit `configs/default.yaml` to change:

- dataset source (`synthetic` or `file`)
- file data paths
- synthetic dataset shape and dimension
- normalization and split ratio
- default HNSW baseline parameters
- Optuna search ranges and number of trials
- multi-objective trial count and Pareto ranking weights
- minimum recall threshold used for Pareto ranking
- output artifact paths

### Dataset Modes

The pipeline supports two config-driven dataset modes under `dataset.source`:

1. `synthetic`
- Uses `dataset.synthetic.*`
- Generates vectors and splits by `query_fraction`

2. `file`
- Uses `dataset.file.path`
- Loads a single matrix (`.npy`, `.npz`, `.csv`) and splits by `query_fraction`
- The default file path is `data/benchmarks/glove100/base.npy`

## Outputs

After running the pipeline, artifacts are written to:

- CSV results in `results/`
- figures in `plots/`
- report in `results/final_report_summary.md`

Key files:

- `results/optimization_history.csv`
- `results/multi_objective_history.csv`
- `results/pareto_ranked_report.csv`
- `results/pareto_ranked_report.md`
- `results/parameter_sweeps.csv`
- `results/default_vs_learned.csv`
- `plots/recall_vs_latency.png`
- `plots/pareto_frontier.png`

When multi-objective optimization is enabled, `plots/pareto_frontier.png` is generated from
`results/multi_objective_history.csv` to match the ranked Pareto report.

## Notes

- Ground truth is computed using exact brute-force nearest neighbors.
- Optimization score is:

	score = recall - lambda * latency_ms

	where lambda is configurable in `configs/default.yaml`.
