from __future__ import annotations

import unittest

import optuna

from src.optimization import build_ranked_pareto_report


def _distributions() -> dict[str, optuna.distributions.BaseDistribution]:
    return {
        "m": optuna.distributions.IntDistribution(low=4, high=64),
        "ef_construction": optuna.distributions.IntDistribution(low=50, high=500),
        "ef_search": optuna.distributions.IntDistribution(low=10, high=300),
    }


class ParetoReportTests(unittest.TestCase):
    def test_ranked_report_filters_low_recall(self) -> None:
        study = optuna.create_study(
            directions=["maximize", "minimize", "minimize", "minimize"],
        )
        distributions = _distributions()

        trials = [
            optuna.trial.create_trial(
                params={"m": 16, "ef_construction": 120, "ef_search": 80},
                distributions=distributions,
                values=[0.999, 0.030, 1.0, 12_000_000],
            ),
            optuna.trial.create_trial(
                params={"m": 12, "ef_construction": 110, "ef_search": 70},
                distributions=distributions,
                values=[0.995, 0.020, 0.7, 11_000_000],
            ),
            optuna.trial.create_trial(
                params={"m": 24, "ef_construction": 150, "ef_search": 120},
                distributions=distributions,
                values=[1.000, 0.050, 1.5, 15_000_000],
            ),
        ]
        for trial in trials:
            study.add_trial(trial)

        report = build_ranked_pareto_report(study, min_recall_for_ranking=0.998)

        self.assertFalse(report.empty)
        self.assertTrue((report["recall"] >= 0.998).all())
        self.assertListEqual(
            report["pareto_rank"].tolist(),
            list(range(1, len(report) + 1)),
        )
        self.assertIn("aggregate_score", report.columns)


if __name__ == "__main__":
    unittest.main()