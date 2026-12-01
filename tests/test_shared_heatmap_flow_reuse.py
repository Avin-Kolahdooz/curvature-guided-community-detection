import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import networkx as nx
import numpy as np

from src import community_detection_utils as cdu


ROOT = Path(__file__).resolve().parents[1]


class SharedHeatmapFlowReuseTests(unittest.TestCase):
    @staticmethod
    def graph():
        graph = nx.disjoint_union(nx.karate_club_graph(), nx.path_graph(4))
        nx.set_node_attributes(graph, {n: n % 2 for n in graph}, "label_gt")
        return graph

    def test_isolated_runner_imports_canonical_utility_from_package(self):
        from src import isolated_orc_runner

        self.assertIs(isolated_orc_runner.cdu, cdu)

    @staticmethod
    def fake_flow(graph, **kwargs):
        result = graph.copy()
        for index, (_, _, data) in enumerate(result.edges(data=True)):
            data["ricciCurvature"] = float(index % 7)
            data["weight"] = 1.0 + index / 100
        return result

    def test_cached_stages_match_standalone_preparation(self):
        graph = self.graph()
        with patch.object(cdu, "run_orc_flow_gcc", side_effect=self.fake_flow):
            for lrc_pct in (0, 20, 100):
                stage = cdu.prepare_heatmap_flow(graph, lrc_pct)
                before = stage["flow_graph"].copy()
                for orc_pct in (10, 50, 100):
                    with self.subTest(lrc=lrc_pct, orc=orc_pct):
                        actual = cdu.prune_heatmap_flow(stage, orc_pct)
                        expected = cdu.prepare_pruning_configuration(
                            graph, lrc_pct, orc_pct, preserve_nodes=False
                        )
                        self.assertTrue(nx.utils.graphs_equal(
                            actual["graph"], expected["graph"]
                        ))
                        self.assertGreaterEqual(
                            actual["prep_time"], stage["prep_time"]
                        )
                self.assertTrue(nx.utils.graphs_equal(stage["flow_graph"], before))

    def test_heatmap_reuses_flow_and_preserves_results(self):
        graph = self.graph()
        expected = {}
        with patch.object(cdu, "run_orc_flow_gcc", side_effect=self.fake_flow):
            for lrc_pct in (0, 20):
                for orc_pct in (0, 10, 50):
                    info = cdu.prepare_pruning_configuration(
                        graph, lrc_pct, orc_pct
                    )
                    expected[(lrc_pct, orc_pct)] = info["graph"]

        seen = []
        original_eval = cdu._shared_eval

        def capture(actual_graph, *args, **kwargs):
            seen.append(actual_graph.copy())
            return original_eval(actual_graph, *args, **kwargs)

        with (
            patch.object(cdu, "run_orc_flow_gcc", side_effect=self.fake_flow) as flow,
            patch.object(cdu, "_shared_eval", side_effect=capture),
        ):
            raw, summary = cdu.run_shared_pruning_heatmap(
                graph, dataset_name="test", lrc_values=(0, 20),
                orc_values=(0, 10, 50), seeds=(0, 1), verbose=False,
            )

        self.assertEqual(flow.call_count, 2)
        self.assertEqual(len(raw), 12)
        self.assertEqual(len(summary), 6)
        self.assertTrue((raw["status"] == "ok").all())
        for row, actual in zip(raw.itertuples(), seen):
            expected_graph = expected[(row.lrc_pct, row.orc_pct)]
            self.assertTrue(nx.utils.graphs_equal(actual, expected_graph))
            ari, nmi, _, n_eval = original_eval(
                expected_graph, graph, "Louvain", row.seed
            )
            self.assertAlmostEqual(row.ARI, ari)
            self.assertAlmostEqual(row.NMI, nmi)
            self.assertEqual(row.n_eval, n_eval)
            self.assertEqual(row.Runtime, row.Prep_time)

    def test_failed_flow_does_not_prevent_zero_orc_result(self):
        graph = self.graph()
        with patch.object(
            cdu, "run_orc_flow_gcc", side_effect=RuntimeError("flow failed")
        ) as flow:
            raw, _ = cdu.run_shared_pruning_heatmap(
                graph, dataset_name="test", lrc_values=(0,),
                orc_values=(10, 0, 50), seeds=(0,), verbose=False,
            )
        self.assertEqual(flow.call_count, 1)
        self.assertEqual(list(raw["status"]), ["failed", "ok", "failed"])
        self.assertIn("flow failed", raw.iloc[2]["error"])

    def test_default_grid_runs_six_flows(self):
        graph = self.graph()
        with (
            patch.object(cdu, "run_orc_flow_gcc", side_effect=self.fake_flow) as flow,
            patch.object(cdu, "_shared_eval", return_value=(0.0, 0.0, 0.0, len(graph))),
        ):
            raw, _ = cdu.run_shared_pruning_heatmap(
                graph, dataset_name="test", seeds=(0,), verbose=False
            )
        self.assertEqual(len(raw), 36)
        self.assertTrue((raw["status"] == "ok").all())
        self.assertEqual(flow.call_count, 6)

    def test_standalone_no_flow_still_preserves_other_components(self):
        graph = self.graph()
        with (
            patch.object(cdu, "run_orc_no_flow", side_effect=self.fake_flow) as no_flow,
            patch.object(cdu, "run_orc_flow_gcc") as flow,
        ):
            info = cdu.prepare_combo_graph(
                graph, lrc_pct=0, orc_pct=50,
                lrc_attribute="custom_lrc", use_ricci_flow=False
            )
        no_flow.assert_called_once()
        flow.assert_not_called()
        self.assertTrue(info["graph"].has_edge(34, 35))
        self.assertIn("custom_lrc", info["graph"][34][35])

    def test_youtube_heatmap_reuses_one_worker_per_lrc_level(self):
        graph = nx.karate_club_graph()
        nx.set_node_attributes(graph, {n: n % 2 for n in graph}, "label_gt")
        notebook = json.loads((ROOT / "Youtube.ipynb").read_text())
        cell = next(
            "".join(item["source"]) for item in notebook["cells"]
            if item["cell_type"] == "code"
            and "CELL 6 — YOUTUBE ARI/NMI HEATMAPS" in "".join(item["source"])
        )
        cell = cell[cell.index("# Serialize H once;"):cell.index(
            "# 5. Summarize and validate the heatmap"
        )]
        launches = []

        def fake_process(command, **kwargs):
            self.assertEqual(command[5], "heatmap_flow")
            launches.append(command)
            settings = json.loads(command[8])
            with open(command[6], "rb") as stream:
                worker_graph = pickle.load(stream)
            stage = cdu.prepare_heatmap_flow(
                worker_graph, settings["lrc_pct"], alpha=settings["alpha"],
                iterations=settings["iterations"], proc=settings["proc"]
            )
            with open(command[7], "wb") as stream:
                pickle.dump(stage, stream)

            class Process:
                returncode = 0

                def communicate(self, timeout):
                    return "", None

            return Process()

        context = {
            "H": graph, "cdu": cdu, "nx": nx, "np": np, "Path": Path, "pickle": pickle,
            "tempfile": tempfile, "subprocess": subprocess, "json": json,
            "sys": sys, "os": os, "PROJECT_DIR": ROOT, "SRC_DIR": ROOT / "src",
            "WORKER_CODE": "test worker", "worker_env_heatmap": {},
            "LRC_HEAT_VALUES": (0, 20), "ORC_HEAT_VALUES": (0, 10, 50),
            "ALPHA": 0.5, "ORC_ITERATIONS": 1, "ORC_PROCESSES": 1,
            "ORC_TIMEOUT_SECONDS": 120, "REFERENCE_NODES": set(graph),
            "N_EVAL": len(graph), "SEEDS": (0,), "heatmap_rows": [],
        }
        with (
            patch.object(cdu, "run_orc_flow_gcc", side_effect=self.fake_flow),
            patch.object(subprocess, "Popen", side_effect=fake_process),
        ):
            exec(compile(cell, "Youtube.ipynb", "exec"), context)

        self.assertEqual(len(launches), 2)
        self.assertEqual(len(context["heatmap_rows"]), 6)
        self.assertEqual(
            [(row["lrc_pct"], row["orc_pct"]) for row in context["heatmap_rows"]],
            [(lrc, orc) for lrc in (0, 20) for orc in (0, 10, 50)],
        )


if __name__ == "__main__":
    unittest.main()
