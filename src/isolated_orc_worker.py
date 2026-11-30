"""Private subprocess worker; run via isolated_orc_runner.py, not directly in notebooks."""
import json
import pickle
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

src_dir = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
input_path = Path(sys.argv[3])
output_path = Path(sys.argv[4])
settings = json.loads(sys.argv[5])
sys.path.insert(0, str(src_dir))
import community_detection_utils as cdu
assert Path(cdu.__file__).resolve() == (src_dir / 'community_detection_utils.py').resolve()
with input_path.open('rb') as stream:
    graph = pickle.load(stream)

alpha = float(settings.get('alpha', 0.5))
iterations = int(settings.get('iterations', 5))
proc = int(settings.get('proc', 2))
method = settings.get('method', 'Sinkhorn')
start = time.perf_counter()

if mode == 'orc':
    result = cdu.prepare_orc_graph(graph, orc_pct=float(settings['orc_pct']),
        alpha=alpha, iterations=iterations, proc=proc, method=method)
elif mode in ('combo', 'combo_no_flow'):
    result = cdu.prepare_combo_graph(graph,
        lrc_pct=float(settings['lrc_pct']), orc_pct=float(settings['orc_pct']),
        alpha=alpha, iterations=iterations, proc=proc, method=method,
        use_ricci_flow=(mode == 'combo'))
elif mode == 'flow_graph':
    # Caller supplies one connected component. Threshold-specific pruning can
    # reuse these weights/curvatures because the ORC flow does not depend on pct.
    assert graph.number_of_nodes() > 0 and nx.is_connected(graph)
    processed = cdu.run_orc_flow_gcc(graph, alpha=alpha, iterations=iterations,
        proc=proc, method=method)
    if set(processed.nodes()) != set(graph.nodes()) or (
        {frozenset(e) for e in processed.edges()} != {frozenset(e) for e in graph.edges()}
    ):
        raise RuntimeError('Ricci flow changed graph topology unexpectedly')
    result = {'graph': processed, 'prep_time': time.perf_counter()-start}
elif mode == 'orc_exact':
    # Exact-edge-budget alternative to the shared percentile-based ORC method.
    result_graph = graph.copy()
    gcc = cdu.get_gcc(graph)
    k = int(settings['n_remove'])
    if not 0 <= k <= gcc.number_of_edges():
        raise ValueError('ORC exact-edge budget exceeds GCC edges')
    use_flow = bool(settings.get('use_flow', True))
    if use_flow:
        processed = cdu.run_orc_flow_gcc(gcc, alpha=alpha, iterations=iterations,
            proc=proc, method=method)
    else:
        processed = cdu.run_orc_no_flow(gcc, alpha=alpha, proc=proc, method=method)
    if set(processed.nodes()) != set(gcc.nodes()) or (
        {frozenset(e) for e in processed.edges()} != {frozenset(e) for e in gcc.edges()}
    ):
        raise RuntimeError('ORC changed topology before exact-budget pruning')
    for u,v,attrs in processed.edges(data=True):
        result_graph[u][v].update(attrs)
    if k:
        edges = list(processed.edges())
        scores = np.asarray([processed[u][v].get('ricciCurvature', np.nan)
                             for u,v in edges], dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite ORC edge scores')
        rng = np.random.default_rng(int(settings.get('edge_seed', 42)))
        selected = np.lexsort((rng.random(len(edges)), scores))[:k]
        result_graph.remove_edges_from(edges[int(i)] for i in selected)
    result = {'graph': result_graph, 'prep_time': time.perf_counter()-start}
else:
    raise ValueError(f'Unknown worker mode: {mode}')

with output_path.open('wb') as stream:
    pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
print(f'Worker completed mode={mode} Tprep={result["prep_time"]:.3f}s', flush=True)
