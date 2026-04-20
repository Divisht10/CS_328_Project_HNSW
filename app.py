from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

WORKSPACE_ROOT = Path(__file__).resolve().parent

EXPECTED_RESULT_FILES = {
    "comparison": "default_vs_learned.csv",
    "optimization_history": "optimization_history.csv",
    "multi_objective_history": "multi_objective_history.csv",
    "parameter_sweeps": "parameter_sweeps.csv",
    "pareto_ranked": "pareto_ranked_report.csv",
    "report_md": "final_report_summary.md",
    "pareto_report_md": "pareto_ranked_report.md",
}

NUMERIC_COLUMNS = {
    "m",
    "ef_construction",
    "ef_search",
    "recall",
    "latency_ms",
    "build_time_s",
    "memory_bytes",
    "score",
    "aggregate_score",
    "pareto_rank",
    "trial_number",
}


@dataclass(frozen=True)
class RunArtifacts:
    name: str
    label: str
    root: Path
    results_dir: Path
    plots_dir: Path


# Backend: artifact discovery and data loading

def _parse_current_timestamp(name: str) -> Optional[datetime]:
    if not name.startswith("current_"):
        return None
    payload = name.replace("current_", "", 1)
    try:
        return datetime.strptime(payload, "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def _format_run_label(folder_name: str) -> str:
    parsed = _parse_current_timestamp(folder_name)
    if parsed is not None:
        return f"Current Run ({parsed.strftime('%Y-%m-%d %H:%M:%S')})"
    if folder_name.lower() == "synthetic":
        return "Synthetic Reference Run"
    if folder_name.lower() == "workspace":
        return "Workspace Latest (results/ + plots/)"
    return folder_name


def _run_sort_key(run: RunArtifacts) -> tuple[int, float | str]:
    timestamp = _parse_current_timestamp(run.name)
    if timestamp is not None:
        return (0, -timestamp.timestamp())
    if run.name.lower() == "synthetic":
        return (1, run.name)
    if run.name.lower() == "workspace":
        return (2, run.name)
    return (3, run.name)


def discover_runs(workspace_root: Path) -> list[RunArtifacts]:
    runs: list[RunArtifacts] = []

    workspace_results = workspace_root / "results"
    if workspace_results.exists():
        runs.append(
            RunArtifacts(
                name="workspace",
                label=_format_run_label("workspace"),
                root=workspace_root,
                results_dir=workspace_results,
                plots_dir=workspace_root / "plots",
            )
        )

    artifacts_root = workspace_root / "artifacts"
    if artifacts_root.exists():
        for folder in artifacts_root.iterdir():
            if not folder.is_dir():
                continue
            results_dir = folder / "results"
            if not results_dir.exists():
                continue
            runs.append(
                RunArtifacts(
                    name=folder.name,
                    label=_format_run_label(folder.name),
                    root=folder,
                    results_dir=results_dir,
                    plots_dir=folder / "plots",
                )
            )

    runs.sort(key=_run_sort_key)
    return runs


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(column).strip() for column in cleaned.columns]

    for column in cleaned.columns:
        if cleaned[column].dtype == object:
            cleaned[column] = cleaned[column].astype(str).str.strip()

    for column in NUMERIC_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    return cleaned


@st.cache_data(show_spinner=False)
def load_csv(path_str: str, modified_at: float) -> pd.DataFrame:
    _ = modified_at
    frame = pd.read_csv(path_str)
    return _clean_frame(frame)


@st.cache_data(show_spinner=False)
def load_text(path_str: str, modified_at: float) -> str:
    _ = modified_at
    return Path(path_str).read_text(encoding="utf-8")


def safe_load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return load_csv(str(path), path.stat().st_mtime)


def safe_load_text(path: Path) -> str:
    if not path.exists():
        return ""
    return load_text(str(path), path.stat().st_mtime)


def _get_configuration_row(df: pd.DataFrame, name: str) -> Optional[pd.Series]:
    if df.empty or "configuration" not in df.columns:
        return None
    matches = df[df["configuration"].str.lower() == name.lower()]
    if matches.empty:
        return None
    return matches.iloc[0]


def _format_path_for_ui(path: Path) -> str:
    try:
        return str(path.relative_to(WORKSPACE_ROOT))
    except ValueError:
        return str(path)


# Frontend: streamlit rendering

def render_header(run: RunArtifacts) -> None:
    st.title("HNSW Experiment Dashboard")
    st.caption(
        "Interactive view of optimization artifacts with plain-language guidance "
        "for comparing speed, quality, and memory trade-offs."
    )

    left, right = st.columns([2, 1])
    with left:
        st.markdown(
            "This app reads generated outputs (CSV, markdown, and PNG plots) and "
            "explains them in a structured way so results are easy to understand."
        )
    with right:
        st.info(
            "Selected Run\n\n"
            f"{run.label}\n\n"
            f"Root: {_format_path_for_ui(run.root)}"
        )


def render_overview(comparison_df: pd.DataFrame) -> None:
    st.subheader("Default vs Learned Snapshot")

    default_row = _get_configuration_row(comparison_df, "default")
    learned_row = _get_configuration_row(comparison_df, "learned")

    if default_row is None or learned_row is None:
        st.warning("Comparison file missing or incomplete. Expected configurations: default, learned.")
        return

    recall_delta = float(learned_row["recall"]) - float(default_row["recall"])
    latency_delta = float(learned_row["latency_ms"]) - float(default_row["latency_ms"])
    build_delta = float(learned_row["build_time_s"]) - float(default_row["build_time_s"])
    memory_delta_mb = (float(learned_row["memory_bytes"]) - float(default_row["memory_bytes"])) / (
        1024.0 * 1024.0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Learned Recall@k", f"{float(learned_row['recall']):.4f}", f"{recall_delta:+.4f}")
    c2.metric(
        "Learned Latency (ms)",
        f"{float(learned_row['latency_ms']):.4f}",
        f"{latency_delta:+.4f}",
        delta_color="inverse",
    )
    c3.metric(
        "Learned Build Time (s)",
        f"{float(learned_row['build_time_s']):.4f}",
        f"{build_delta:+.4f}",
        delta_color="inverse",
    )
    c4.metric(
        "Learned Memory (MB)",
        f"{float(learned_row['memory_bytes']) / (1024.0 * 1024.0):.2f}",
        f"{memory_delta_mb:+.2f}",
        delta_color="inverse",
    )

    st.dataframe(comparison_df, use_container_width=True)


def render_optimization_tab(opt_history_df: pd.DataFrame, mo_history_df: pd.DataFrame) -> None:
    st.subheader("Optimization History")

    source_name = "multi_objective_history.csv"
    source_df = mo_history_df
    if source_df.empty:
        source_name = "optimization_history.csv"
        source_df = opt_history_df

    if source_df.empty:
        st.warning("No optimization history file was found for this run.")
        return

    chart_df = source_df.copy()
    if "trial_number" not in chart_df.columns:
        chart_df["trial_number"] = chart_df.index + 1

    st.caption(f"Visualization source: {source_name}")

    fig = px.scatter(
        chart_df,
        x="latency_ms",
        y="recall",
        color="build_time_s" if "build_time_s" in chart_df.columns else None,
        size="memory_bytes" if "memory_bytes" in chart_df.columns else None,
        hover_data=[
            col
            for col in ["trial_number", "m", "ef_construction", "ef_search", "build_time_s", "memory_bytes"]
            if col in chart_df.columns
        ],
        title="Recall vs Latency Across Trials",
    )
    st.plotly_chart(fig, use_container_width=True)

    if "score" in opt_history_df.columns and not opt_history_df.empty:
        score_df = opt_history_df.copy()
        score_df["trial_number"] = score_df.index + 1
        score_fig = px.line(
            score_df,
            x="trial_number",
            y="score",
            markers=True,
            title="Single-Objective Score by Trial",
        )
        st.plotly_chart(score_fig, use_container_width=True)


def render_pareto_tab(pareto_df: pd.DataFrame) -> None:
    st.subheader("Ranked Pareto Candidates")

    if pareto_df.empty:
        st.warning("No ranked Pareto report was found for this run.")
        return

    top_n = st.slider("Rows to display", min_value=5, max_value=min(50, len(pareto_df)), value=min(15, len(pareto_df)))
    top_df = pareto_df.head(top_n)

    st.dataframe(top_df, use_container_width=True)

    if {"latency_ms", "recall", "pareto_rank"}.issubset(top_df.columns):
        fig = px.scatter(
            top_df,
            x="latency_ms",
            y="recall",
            color="pareto_rank",
            size="aggregate_score" if "aggregate_score" in top_df.columns else None,
            hover_data=[
                col
                for col in ["trial_number", "m", "ef_construction", "ef_search", "build_time_s", "memory_bytes", "aggregate_score"]
                if col in top_df.columns
            ],
            title="Top Pareto Trials: Recall vs Latency",
        )
        st.plotly_chart(fig, use_container_width=True)


def _choose_varying_parameter(df: pd.DataFrame) -> Optional[str]:
    for column in ["m", "ef_construction", "ef_search"]:
        if column in df.columns and df[column].nunique(dropna=True) > 1:
            return column
    return None


def render_sweeps_tab(sweeps_df: pd.DataFrame) -> None:
    st.subheader("Parameter Sweep Explorer")

    if sweeps_df.empty:
        st.warning("No parameter_sweeps.csv file was found for this run.")
        return

    if "experiment" not in sweeps_df.columns:
        st.warning("Sweep file is missing the experiment column.")
        return

    experiments = sorted(sweeps_df["experiment"].dropna().unique().tolist())
    selected_experiment = st.selectbox("Choose sweep", experiments)

    selected_df = sweeps_df[sweeps_df["experiment"] == selected_experiment].copy()
    selected_df = selected_df.sort_values(by=[col for col in ["m", "ef_construction", "ef_search"] if col in selected_df.columns])

    varying_parameter = _choose_varying_parameter(selected_df)
    if varying_parameter is None:
        st.warning("Could not infer which parameter varies in this sweep.")
        st.dataframe(selected_df, use_container_width=True)
        return

    col1, col2 = st.columns(2)

    with col1:
        recall_fig = px.line(
            selected_df,
            x=varying_parameter,
            y="recall",
            markers=True,
            title=f"Recall vs {varying_parameter}",
        )
        st.plotly_chart(recall_fig, use_container_width=True)

    with col2:
        latency_fig = px.line(
            selected_df,
            x=varying_parameter,
            y="latency_ms",
            markers=True,
            title=f"Latency vs {varying_parameter}",
        )
        st.plotly_chart(latency_fig, use_container_width=True)

    tradeoff_fig = px.scatter(
        selected_df,
        x="latency_ms",
        y="recall",
        size="build_time_s" if "build_time_s" in selected_df.columns else None,
        hover_data=[col for col in ["m", "ef_construction", "ef_search", "memory_bytes"] if col in selected_df.columns],
        title="Trade-off View (Recall vs Latency)",
    )
    st.plotly_chart(tradeoff_fig, use_container_width=True)

    st.dataframe(selected_df, use_container_width=True)


def render_reports_tab(run: RunArtifacts) -> None:
    st.subheader("Reports and Plot Gallery")

    summary_markdown = safe_load_text(run.results_dir / EXPECTED_RESULT_FILES["report_md"])
    pareto_markdown = safe_load_text(run.results_dir / EXPECTED_RESULT_FILES["pareto_report_md"])

    left, right = st.columns(2)
    with left:
        st.markdown("### Final Report Summary")
        if summary_markdown:
            st.markdown(summary_markdown)
        else:
            st.info("final_report_summary.md not found for this run.")

    with right:
        st.markdown("### Pareto Ranked Report")
        if pareto_markdown:
            st.markdown(pareto_markdown)
        else:
            st.info("pareto_ranked_report.md not found for this run.")

    st.markdown("### Plot Gallery")
    plot_paths = sorted(run.plots_dir.glob("*.png")) if run.plots_dir.exists() else []
    if not plot_paths:
        st.info("No plot images found in this run.")
        return

    for image_path in plot_paths:
        st.image(str(image_path), caption=image_path.name, use_container_width=True)


def render_file_health_table(run: RunArtifacts) -> None:
    st.subheader("Artifact File Health")

    rows: list[dict[str, str]] = []
    for logical_name, filename in EXPECTED_RESULT_FILES.items():
        file_path = run.results_dir / filename
        rows.append(
            {
                "artifact": logical_name,
                "file": _format_path_for_ui(file_path),
                "status": "present" if file_path.exists() else "missing",
            }
        )

    table_df = pd.DataFrame(rows)
    st.dataframe(table_df, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="HNSW Streamlit Dashboard", layout="wide")

    runs = discover_runs(WORKSPACE_ROOT)
    if not runs:
        st.error("No run artifacts found. Run the training pipeline first to generate results.")
        st.stop()

    labels = [run.label for run in runs]
    default_index = 0

    selected_label = st.sidebar.selectbox("Select experiment run", labels, index=default_index)
    selected_run = next(run for run in runs if run.label == selected_label)

    st.sidebar.markdown("### Paths")
    st.sidebar.write(f"run root: {_format_path_for_ui(selected_run.root)}")
    st.sidebar.write(f"results: {_format_path_for_ui(selected_run.results_dir)}")
    st.sidebar.write(f"plots: {_format_path_for_ui(selected_run.plots_dir)}")

    comparison_df = safe_load_csv(selected_run.results_dir / EXPECTED_RESULT_FILES["comparison"])
    opt_history_df = safe_load_csv(selected_run.results_dir / EXPECTED_RESULT_FILES["optimization_history"])
    mo_history_df = safe_load_csv(selected_run.results_dir / EXPECTED_RESULT_FILES["multi_objective_history"])
    sweeps_df = safe_load_csv(selected_run.results_dir / EXPECTED_RESULT_FILES["parameter_sweeps"])
    pareto_df = safe_load_csv(selected_run.results_dir / EXPECTED_RESULT_FILES["pareto_ranked"])

    render_header(selected_run)
    render_overview(comparison_df)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Optimization",
            "Pareto",
            "Parameter Sweeps",
            "Reports and Files",
        ]
    )

    with tab1:
        render_optimization_tab(opt_history_df=opt_history_df, mo_history_df=mo_history_df)

    with tab2:
        render_pareto_tab(pareto_df)

    with tab3:
        render_sweeps_tab(sweeps_df)

    with tab4:
        render_reports_tab(selected_run)
        render_file_health_table(selected_run)

    st.markdown("---")
    st.caption(
        "Run locally with: streamlit run app.py | "
        "Deploy on Streamlit Community Cloud by connecting this repository and using app.py as entrypoint."
    )


if __name__ == "__main__":
    main()
