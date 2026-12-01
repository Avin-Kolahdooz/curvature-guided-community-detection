"""Subprocess-safe ORC graph preparation plus shared Facebook/YouTube experiments.

All scientific operations are delegated to community_detection_utils; only
process isolation, cached sensitivity exploration, and orchestration live here.
"""
from __future__ import annotations

import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

if __package__:
    from . import community_detection_utils as cdu
else:
    import community_detection_utils as cdu


def run_isolated_preparation(graph, *, mode, src_dir, timeout_seconds=900,
                             alpha=0.5, iterations=5, proc=2, method='Sinkhorn',
                             **extra):
    """Run one curvature preparation in its own process.

    Return (info, worker_wall_time); info['prep_time'] excludes IPC/startup.
    """
    src_dir = Path(src_dir).resolve()
    assert (src_dir / 'community_detection_utils.py').is_file()
    worker_file = src_dir / 'isolated_orc_worker.py'
    if not worker_file.is_file():
        raise FileNotFoundError(worker_file)
    env = os.environ.copy()
    for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        env[var] = '1'
    params = dict(alpha=alpha, iterations=iterations, proc=proc, method=method, **extra)
    with tempfile.TemporaryDirectory(prefix='isolated_orc_') as temp:
        inp, out = Path(temp)/'graph.pkl', Path(temp)/'info.pkl'
        with inp.open('wb') as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
        cmd = [sys.executable, '-u', str(worker_file), str(src_dir), mode,
               str(inp), str(out), json.dumps(params)]
        t0 = time.perf_counter()
        process = subprocess.Popen(cmd, cwd=str(src_dir.parent), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=True)
        try:
            output, _ = process.communicate(timeout=timeout_seconds)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if os.name == 'posix':
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            output, _ = process.communicate()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise TimeoutError(f'{mode} timed out ({timeout_seconds}s):\n{output[-12000:]}') from exc
            raise
        wall_time = time.perf_counter() - t0
        if process.returncode:
            raise RuntimeError(f'{mode} failed (exit {process.returncode}):\n{output[-12000:]}')
        if not out.is_file():
            raise RuntimeError(f'{mode} worker wrote no output: {output[-12000:]}')
        with out.open('rb') as f:
            info = pickle.load(f)
    if float(info['prep_time']) < 0:
        raise ValueError('Invalid preprocessing time')
    return info, wall_time


def run_isolated_heatmap(graph, *, src_dir, dataset_name,
                         lrc_values=(0,2,5,10,20,30),
                         orc_values=(0,2,5,10,20,30),
                         alpha=0.5, iterations=5,
                         seeds=(0,1,2,3,4,42), proc=2,
                         timeout_seconds=900, verbose=True):
    """One ORC flow per LRC level, reusing its curvature for all ORC thresholds.

    Each reported Tprep includes the full LRC + ORC + pruning stage timings,
    although cached ORC flow prevents recomputing identical curvature 5x.
    ARI/NMI always evaluate against the same reference-node set.
    """
    rows=[]
    reference_nodes=set(graph)
    for lrc_pct in lrc_values:
        if lrc_pct == 0:
            stage=graph.copy()
            t_lrc=0.0
        else:
            lrc = cdu.prepare_lrc_graph(graph, lrc_pct=float(lrc_pct),
                                        print_distribution=False)
            stage=lrc['graph']
            t_lrc=float(lrc['prep_time'])
        positive_orc = any(float(x)>0 for x in orc_values)
        flow_graph, non_gcc, t_flow, t_decomp = None, None, 0.0, 0.0
        if positive_orc:
            decomp_start=time.perf_counter()
            gcc=cdu.get_gcc(stage)
            non_gcc=stage.subgraph(set(stage)-set(gcc)).copy()
            t_decomp=time.perf_counter()-decomp_start
            if gcc.number_of_edges() > 0:
                info, _ = run_isolated_preparation(gcc, src_dir=src_dir,
                    mode='flow_graph', alpha=alpha, iterations=iterations,
                    proc=proc, timeout_seconds=timeout_seconds)
                flow_graph=info['graph']
                t_flow=float(info['prep_time'])
        for orc_pct in orc_values:
            if float(orc_pct)==0:
                prepared = stage.copy()
                t_prep=t_lrc
            else:
                if flow_graph is None:
                    raise RuntimeError('Cannot run ORC on an edgeless GCC')
                t0=time.perf_counter()
                processed_gcc,_,_=cdu.prune_by_percentile(
                    flow_graph, 'ricciCurvature', float(orc_pct))
                prepared=nx.compose(processed_gcc, non_gcc)
                t_prune=time.perf_counter()-t0
                t_prep=t_lrc+t_decomp+t_flow+t_prune
            evaluated=cdu.restore_reference_nodes(prepared, graph)
            assert set(evaluated)==reference_nodes
            for seed in seeds:
                partition=cdu.run_louvain(evaluated, seed=int(seed))
                ari,nmi,n_eval=cdu.eval_partition(evaluated, partition)
                if n_eval != len(graph):
                    raise RuntimeError('Heatmap evaluations have different node counts')
                rows.append(dict(Dataset=dataset_name, seed=int(seed),
                    lrc_pct=float(lrc_pct), orc_pct=float(orc_pct),
                    ARI=ari, NMI=nmi, Prep_time=t_prep,
                    V=prepared.number_of_nodes(), E=prepared.number_of_edges(),
                    n_eval=n_eval, status='ok'))
            if verbose:
                print(f'{dataset_name}: LRC={lrc_pct:g}% ORC={orc_pct:g}% '
                      f'| Tprep={t_prep:.3f}s | n_eval={len(graph)}', flush=True)
    raw=pd.DataFrame(rows)
    summary=raw.groupby(['lrc_pct','orc_pct'], as_index=False).agg(
        ARI_mean=('ARI','mean'), ARI_std=('ARI','std'),
        NMI_mean=('NMI','mean'), NMI_std=('NMI','std'),
        Prep_time_mean=('Prep_time','mean'),
        V_mean=('V','mean'), E_mean=('E','mean'),
        n_eval_mean=('n_eval','mean'), n_runs=('seed','nunique'))
    if len(summary)!=len(lrc_values)*len(orc_values) or not summary.n_runs.eq(len(seeds)).all():
        raise AssertionError('Incomplete heatmap grid')
    return raw,summary


def run_isolated_baselines(graph, *, prepared_info, src_dir, dataset_name,
                           seeds=(0,1,2,3,4,42), alpha=0.5, iterations=5,
                           edge_seed=42, proc=2, timeout_seconds=900,
                           run_extra_orc=True, run_orc_matched=False,
                           verbose=True):
    """Reusable baseline orchestration; only this experiment reports total time.

    Original, existing LRC/ORC/Hybrid, exact-edge baselines, ablations.
    Original LRC and ORC are not necessarily equal-edge with Hybrid;
    all newly pruned baselines are matched to Hybrid's final edge count.
    """
    required={'LRC_only','ORC_RF_only','Hybrid_LRC_ORC_RF'}
    if not required.issubset(prepared_info):
        raise ValueError('Missing primary prepared methods')
    base=graph.copy()
    for u,v in base.edges():
        base[u][v].setdefault('weight',1.0)
    n=len(base); m=base.number_of_edges()
    graphs={'Original':base}
    prep={'Original':0.0}
    actual_nodes={'Original':n}
    for key in ('LRC_only','ORC_RF_only','Hybrid_LRC_ORC_RF'):
        info=prepared_info[key]
        raw_graph=info['graph']
        actual_nodes[key]=raw_graph.number_of_nodes()
        graphs[key]=cdu.restore_reference_nodes(raw_graph, base)
        prep[key]=float(info['prep_time'])
    target=graphs['Hybrid_LRC_ORC_RF'].number_of_edges()
    total_remove=m-target
    first_remove=int(prepared_info['Hybrid_LRC_ORC_RF']['removed_lrc'])
    second_remove=total_remove-first_remove
    if not (0 <= first_remove <= total_remove):
        raise ValueError('Inconsistent Hybrid edge removal budget')

    def register(key, builder):
        t0=time.perf_counter()
        fresh=builder()
        elapsed=time.perf_counter()-t0
        new=cdu.restore_reference_nodes(fresh,base)
        if set(new)!=set(base) or new.number_of_edges()!=target:
            raise AssertionError(f'{key} violates equal-edge or node constraint')
        graphs[key]=new
        prep[key]=elapsed
        actual_nodes[key]=fresh.number_of_nodes()
        if verbose:
            print(f'{key}: edges={target} Tprep={elapsed:.3f}s',flush=True)

    # Classical and LRC matched baselines; reuse shared utility implementations.
    for criterion in ('Random','Jaccard','Triangle','Forman','LRC'):
        key=criterion+'_only' if criterion!='LRC' else 'LRC_only_matched'
        register(key, lambda c=criterion: cdu.prune_exact_edge_budget(
            base, total_remove, c, seed=edge_seed))

    if run_extra_orc:
        for criterion in ('Random','Jaccard','Forman'):
            t0=time.perf_counter()
            first=cdu.prune_exact_edge_budget(base,first_remove,criterion,
                                              seed=edge_seed)
            first_time=time.perf_counter()-t0
            result,_=run_isolated_preparation(first,mode='orc_exact',src_dir=src_dir,
                n_remove=first.number_of_edges()-target, use_flow=True,
                edge_seed=edge_seed,alpha=alpha,iterations=iterations,
                proc=proc,timeout_seconds=timeout_seconds)
            new=cdu.restore_reference_nodes(result['graph'],base)
            if set(new)!=set(base) or new.number_of_edges()!=target:
                raise AssertionError(f'{criterion}_ORC_RF: invalid edge budget')
            key=criterion+'_ORC_RF'
            graphs[key]=new
            actual_nodes[key]=result['graph'].number_of_nodes()
            prep[key]=first_time+float(result['prep_time'])
            if verbose: print(f'{key}: Tprep={prep[key]:.3f}s',flush=True)

    if run_orc_matched:
        result,_=run_isolated_preparation(base,mode='orc_exact',src_dir=src_dir,
            n_remove=total_remove, use_flow=True,edge_seed=edge_seed,
            alpha=alpha,iterations=iterations,proc=proc,
            timeout_seconds=timeout_seconds)
        register('ORC_RF_only_matched', lambda: result['graph'])
        prep['ORC_RF_only_matched']=float(result['prep_time'])

    # No-flow hybrid is an exact-edge ablation, matching the old Facebook design.
    t0=time.perf_counter()
    first=cdu.prune_exact_edge_budget(base,first_remove,'LRC',seed=edge_seed)
    first_time=time.perf_counter()-t0
    result,_=run_isolated_preparation(first,mode='orc_exact',src_dir=src_dir,
        n_remove=second_remove,use_flow=False,edge_seed=edge_seed,
        alpha=alpha,iterations=iterations,proc=proc,
        timeout_seconds=timeout_seconds)
    graphs['Hybrid_without_flow']=cdu.restore_reference_nodes(result['graph'],base)
    prep['Hybrid_without_flow']=first_time+float(result['prep_time'])
    actual_nodes['Hybrid_without_flow']=result['graph'].number_of_nodes()
    if graphs['Hybrid_without_flow'].number_of_edges()!=target:
        raise AssertionError('No-flow ablation differs in edge budget')

    t0=time.perf_counter()
    unit=graphs['Hybrid_LRC_ORC_RF'].copy()
    nx.set_edge_attributes(unit,1.0,'weight')
    graphs['Hybrid_unit_weights']=unit
    prep['Hybrid_unit_weights']=prep['Hybrid_LRC_ORC_RF']+time.perf_counter()-t0
    actual_nodes['Hybrid_unit_weights']=actual_nodes['Hybrid_LRC_ORC_RF']

    results=[]
    for key,prepared in graphs.items():
        for algo in ('Louvain','Leiden'):
            for seed in seeds:
                t0=time.perf_counter()
                if algo=='Louvain':
                    partition=cdu.run_louvain(prepared,seed=int(seed))
                else:
                    partition=cdu.run_leiden(prepared,seed=int(seed))
                cluster_time=time.perf_counter()-t0
                ari,nmi,n_eval=cdu.eval_partition(prepared,partition)
                if n_eval!=n:
                    raise AssertionError('Baseline evaluated node count changed')
                results.append(dict(Dataset=dataset_name,Method=key,
                    Algorithm=algo,Seed=int(seed),ARI=ari,NMI=nmi,
                    PrepTime=prep[key],ClusterTime=cluster_time,
                    TotalTime=prep[key]+cluster_time,
                    OriginalNodes=n,RawOutputNodes=actual_nodes[key],
                    RemainingNodes=n,OriginalEdges=m,
                    RemainingEdges=prepared.number_of_edges(),
                    RemovedEdges=m-prepared.number_of_edges(),
                    EvaluatedNodes=n,Components=nx.number_connected_components(prepared),
                    IsolatedNodes=nx.number_of_isolates(prepared)))
    raw=pd.DataFrame(results)
    summary=raw.groupby(['Method','Algorithm'],as_index=False).agg(
        ARI_mean=('ARI','mean'),ARI_std=('ARI','std'),
        NMI_mean=('NMI','mean'),NMI_std=('NMI','std'),
        Time_mean=('TotalTime','mean'),Time_std=('TotalTime','std'),
        PrepTime=('PrepTime','first'),
        ClusterTime_mean=('ClusterTime','mean'),
        Edges=('RemainingEdges','first'), Nodes=('RawOutputNodes','first'),
        EvaluatedNodes=('EvaluatedNodes','first'),
        Components=('Components','first'),IsolatedNodes=('IsolatedNodes','first')
    ).sort_values(['Algorithm','ARI_mean'],ascending=[True,False]).reset_index(drop=True)
    if not np.allclose(summary.Time_mean,
                       summary.PrepTime+summary.ClusterTime_mean):
        raise AssertionError('Total runtime accounting mismatch')
    return raw,summary
