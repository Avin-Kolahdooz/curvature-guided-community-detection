import unittest
from itertools import count
from unittest.mock import patch

import networkx as nx
import numpy as np

from src import community_detection_utils as cdu


class SweepPreparationReuseTests(unittest.TestCase):
    @staticmethod
    def make_graph() -> nx.Graph:
        """Return a labeled graph fixture for sweep tests."""
        graph = nx.karate_club_graph()
        nx.set_node_attributes(
            graph,
            {node: data["club"] for node, data in graph.nodes(data=True)},
            "label_gt",
        )
        return graph

    @staticmethod
    def fake_orc_flow(graph: nx.Graph, **kwargs: object) -> nx.Graph:
        """Return a copy with deterministic ORC values instead of running flow.

        Args:
            graph: GCC input whose topology and attributes must be preserved.
            **kwargs: ORC options accepted by the production flow function.

        Returns:
            A graph copy with deterministic ``ricciCurvature`` edge values,
            enabling fast tests of cutoff reuse without invoking the solver.
        """
        output = graph.copy()
        for index, (_, _, data) in enumerate(output.edges(data=True)):
            data["ricciCurvature"] = float(index)
        return output

    def test_compute_lrc_uses_cached_neighborhoods_without_changing_values(
        self,
    ) -> None:
        """Check LRC values for triangles, paths, cycles, and isolated nodes."""
        graph = nx.Graph()
        graph.add_edges_from(
            [
                (0, 1),
                (1, 2),
                (2, 0),
                (3, 4),
                (4, 5),
                (6, 7),
                (7, 8),
                (8, 9),
                (9, 6),
            ]
        )
        graph.add_node(10)

        with patch.object(graph, "neighbors", wraps=graph.neighbors) as neighbors:
            result = cdu.compute_LRC(graph, attribute="curvature")

        self.assertIs(result, graph)
        self.assertEqual(neighbors.call_count, len(graph))
        self.assertEqual(graph.number_of_nodes(), 11)
        self.assertEqual(graph.number_of_edges(), 9)
        for u, v in [(0, 1), (1, 2), (2, 0)]:
            self.assertAlmostEqual(graph[u][v]["curvature"], 1.5)
        for u, v in [(3, 4), (4, 5)]:
            self.assertAlmostEqual(graph[u][v]["curvature"], 1.0)
        for u, v in [(6, 7), (7, 8), (8, 9), (9, 6)]:
            self.assertAlmostEqual(graph[u][v]["curvature"], 0.0)

    def test_community_metrics_reuses_neighborhood_cache_across_calls(
        self,
    ) -> None:
        """Check cached neighborhoods preserve metrics and avoid graph lookups."""
        graph = self.make_graph()
        community = set(range(12))
        expected = cdu.compute_community_metrics(graph, community)
        neighborhood_cache = {}

        first = cdu.compute_community_metrics(
            graph,
            community,
            neighborhood_cache=neighborhood_cache,
        )
        self.assertEqual(first, expected)
        self.assertTrue(neighborhood_cache)

        with patch.object(
            graph,
            "neighbors",
            wraps=graph.neighbors,
        ) as neighbor_lookup:
            cached = cdu.compute_community_metrics(
                graph,
                community,
                neighborhood_cache=neighborhood_cache,
            )

        self.assertEqual(cached, expected)
        neighbor_lookup.assert_not_called()

        label_cache = {}
        expected_label = cdu.compute_label_metrics(graph, label="Mr. Hi")
        first_label = cdu.compute_label_metrics(
            graph,
            label="Mr. Hi",
            neighborhood_cache=label_cache,
        )
        self.assertEqual(first_label, expected_label)

        with patch.object(
            graph,
            "neighbors",
            wraps=graph.neighbors,
        ) as neighbor_lookup:
            cached_label = cdu.compute_label_metrics(
                graph,
                label="Mr. Hi",
                neighborhood_cache=label_cache,
            )

        self.assertEqual(cached_label, expected_label)
        neighbor_lookup.assert_not_called()

    def test_cached_metrics_preserve_cut_edges_and_unordered_node_types(self) -> None:
        graph = nx.Graph()
        graph.add_edges_from([(0, "x"), ("x", 2)])
        cache = {}
        result = cdu.compute_community_metrics(
            graph, {2}, neighborhood_cache=cache
        )
        self.assertEqual(result["boundary_edges"], 1)
        self.assertEqual(result["conductance"], nx.conductance(graph, {2}))

    def test_sensitivity_reuses_lrc_and_flow_across_orc_percentages(self) -> None:
        """Check shared LRC/flow call counts, output order, and prep-only runtime."""
        graph = self.make_graph()

        with (
            patch.object(
                cdu,
                "compute_LRC",
                wraps=cdu.compute_LRC,
            ) as compute_lrc,
            patch.object(
                cdu,
                "run_orc_flow_gcc",
                side_effect=self.fake_orc_flow,
            ) as run_flow,
        ):
            results = cdu.run_combo_sensitivity(
                graph=graph,
                lrc_pcts=[0, 10],
                orc_pcts=[0, 50],
                alphas=[0.3, 0.5],
                seeds=[1],
                verbose=False,
            )

        self.assertEqual(compute_lrc.call_count, 1)
        self.assertEqual(run_flow.call_count, 4)
        self.assertEqual(len(results), 8)
        self.assertTrue((results["status"] == "ok").all())
        self.assertEqual(
            list(
                zip(
                    results["alpha"],
                    results["lrc_pct"],
                    results["orc_pct"],
                )
            ),
            [
                (alpha, lrc_pct, orc_pct)
                for alpha in [0.3, 0.5]
                for lrc_pct in [0, 10]
                for orc_pct in [0, 50]
            ],
        )
        self.assertTrue(
            (
                results["runtime_sec"]
                == results["prep_time"]
            ).all()
        )

    def test_heatmap_reuses_lrc_and_flow_across_orc_percentages(self) -> None:
        """Check heatmap cells share LRC and one flow per LRC cutoff."""
        graph = self.make_graph()

        with (
            patch.object(
                cdu,
                "compute_LRC",
                wraps=cdu.compute_LRC,
            ) as compute_lrc,
            patch.object(
                cdu,
                "run_orc_flow_gcc",
                side_effect=self.fake_orc_flow,
            ) as run_flow,
        ):
            raw_results, _ = cdu.run_real_dataset_heatmap(
                graph=graph,
                dataset_name="test",
                orc_iterations=1,
                lrc_pcts=[0, 10],
                orc_pcts=[0, 25, 50],
                seeds=[1],
                alpha=0.3,
                plot=False,
            )

        self.assertEqual(compute_lrc.call_count, 1)
        self.assertEqual(run_flow.call_count, 2)
        self.assertEqual(len(raw_results), 6)
        self.assertTrue((raw_results["status"] == "ok").all())
        self.assertTrue(
            (
                raw_results["Runtime"]
                == raw_results["Prep_time"]
            ).all()
        )

    def test_heatmap_preserves_combo_flow_at_zero_cutoffs(self) -> None:
        """Check legacy heatmap zero cutoffs still use the combo pipeline."""
        graph = self.make_graph()
        evaluated_graphs = {}
        evaluate_prepared_graph = cdu.evaluate_prepared_graph

        def capture_evaluation(info, **kwargs):
            evaluated_graphs[(info["pct_lrc"], info["pct_orc"])] = info["graph"].copy()
            return evaluate_prepared_graph(info, **kwargs)

        with (
            patch.object(
                cdu,
                "run_orc_flow_gcc",
                side_effect=self.fake_orc_flow,
            ) as run_flow,
            patch.object(
                cdu,
                "evaluate_prepared_graph",
                side_effect=capture_evaluation,
            ),
        ):
            raw_results, _ = cdu.run_real_dataset_heatmap(
                graph=graph,
                dataset_name="test",
                lrc_pcts=[0, 10],
                orc_pcts=[0, 50],
                seeds=[1],
                plot=False,
            )

        self.assertEqual(run_flow.call_count, 2)
        self.assertEqual(len(raw_results), 4)
        for key in [(0, 0), (10, 0)]:
            self.assertIn(
                "ricciCurvature",
                next(iter(evaluated_graphs[key].edges(data=True)))[2],
            )

    def test_sweep_matches_standalone_combo_preparations(self) -> None:
        graph = nx.disjoint_union(self.make_graph(), nx.path_graph(4))
        graph_lrc = [0, 10, 100]
        graph_orc = [0, 25, 100]
        with patch.object(cdu, "run_orc_flow_gcc", side_effect=self.fake_orc_flow):
            expected = {
                (alpha, lrc, orc): cdu.prepare_combo_graph(
                    graph, lrc, orc, alpha=alpha, iterations=1
                )
                for alpha in (0.3, 0.5)
                for lrc in graph_lrc
                for orc in graph_orc
            }
            results = list(cdu._combo_sweep_preparations(
                graph, graph_lrc, graph_orc, (0.3, 0.5),
                iterations=1, method="Sinkhorn", weight="weight"
            ))
        self.assertEqual(len(results), len(expected))
        for alpha, lrc, orc, info, error in results:
            self.assertIsNone(error)
            reference = expected[(alpha, lrc, orc)]
            self.assertTrue(nx.utils.graphs_equal(info["graph"], reference["graph"]))
            for key in ("removed_lrc", "removed_orc", "cutoff_lrc"):
                self.assertEqual(info[key], reference[key])
            if reference["cutoff_orc"] is None:
                self.assertIsNone(info["cutoff_orc"])
            elif not np.isnan(reference["cutoff_orc"]):
                self.assertEqual(info["cutoff_orc"], reference["cutoff_orc"])

    def test_sweep_reports_full_shared_preparation_time(self) -> None:
        ticks = count()
        with (
            patch.object(cdu.time, "perf_counter", side_effect=lambda: next(ticks)),
            patch.object(cdu, "run_orc_flow_gcc", side_effect=self.fake_orc_flow),
        ):
            results = list(cdu._combo_sweep_preparations(
                self.make_graph(), [0], [0, 50], [0.5],
                iterations=1, method="Sinkhorn", weight="weight"
            ))
        self.assertEqual([result[3]["prep_time"] for result in results], [4, 4])

    def test_invalid_cutoff_does_not_invalidate_other_sweep_cells(self) -> None:
        with patch.object(
            cdu, "run_orc_flow_gcc", side_effect=self.fake_orc_flow
        ) as flow:
            results = cdu.run_combo_sensitivity(
                self.make_graph(), lrc_pcts=[0], orc_pcts=[10, 101, 20],
                seeds=[1], verbose=False,
            )
        self.assertEqual(flow.call_count, 1)
        self.assertEqual(list(results["status"]), ["ok", "failed", "ok"])
        self.assertIn("pct must be between", results.iloc[1]["error"])

    def test_single_configuration_no_flow_path_is_preserved(self) -> None:
        """Check standalone preparation still honors the no-flow option."""
        graph = self.make_graph()

        with (
            patch.object(
                cdu,
                "run_orc_no_flow",
                side_effect=self.fake_orc_flow,
            ) as run_no_flow,
            patch.object(cdu, "run_orc_flow_gcc") as run_flow,
        ):
            info = cdu.prepare_combo_graph(
                graph=graph,
                lrc_pct=0,
                orc_pct=0,
                use_ricci_flow=False,
            )

        run_no_flow.assert_called_once()
        run_flow.assert_not_called()
        self.assertEqual(info["method_base"], "LRC→ORC combo (No Flow)")

    def test_non_gcc_components_are_reattached_after_orc_pruning(self) -> None:
        """Check ORC pruning leaves the non-GCC LRC component untouched."""
        graph = nx.Graph()
        graph.add_edges_from([(0, 1), (1, 2), (2, 3), (4, 5)])

        with patch.object(
            cdu,
            "run_orc_flow_gcc",
            side_effect=self.fake_orc_flow,
        ):
            info = cdu.prepare_combo_graph(
                graph=graph,
                lrc_pct=0,
                orc_pct=100,
                iterations=1,
            )

        self.assertEqual(set(info["graph"].edges()), {(4, 5)})


if __name__ == "__main__":
    unittest.main()
