# Curvature-Guided Community Detection

This repository explores whether curvature-based graph sparsification can
improve the trade-off between community-detection accuracy and runtime. It
includes experiments on four [SNAP](https://snap.stanford.edu/data/) datasets
(Amazon, DBLP, Facebook, and YouTube) and synthetic stochastic block model
(SBM) graphs.

The experiments compare unpruned baselines with:

- **LRC-only:** compute lower Ricci curvature and prune low-curvature edges.
- **ORC-only:** apply Ollivier-Ricci curvature and Ricci flow before pruning.
- **Hybrid LRC + ORC:** prune with LRC first, then apply ORC and Ricci flow to
  the reduced graph before further pruning.

The notebooks use Louvain and, in baseline comparisons, Leiden clustering.
Adjusted Rand index (ARI) and normalized mutual information (NMI) compare
detected communities with benchmark labels. Results depend on the dataset,
selected subgraph, parameters, seeds, and runtime environment; the hybrid
method is not guaranteed to be faster or more accurate in every experiment.

## Quick start

From the repository root, create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate community_detection_environment
python -m ipykernel install --user --name community_detection_environment --display-name "Python (community_detection_environment)"
jupyter notebook
```

Open a notebook, select the **Python (community_detection_environment)**
kernel, and run its cells in order. The environment specifies Python 3.11 and
the required dependencies. Start the kernel from the repository root or one of
its subdirectories: notebooks locate the root by searching the kernel's
working directory and its parents.

The real-data notebooks need internet access when their SNAP files are
missing. ORC and Ricci flow can be expensive; review the notebook's settings,
including process counts, timeouts, and optional experiment flags, before
running a full sweep. The Facebook setup cell checks for the shared helper
files; it does not require a separate ZIP setup.

## Notebooks and code

| Notebook | Experiment |
| --- | --- |
| [Amazon.ipynb](Amazon.ipynb) | SNAP Amazon product co-purchasing communities |
| [DBLP.ipynb](DBLP.ipynb) | SNAP DBLP collaboration communities |
| [Facebook.ipynb](Facebook.ipynb) | SNAP Facebook ego-network circles |
| [Youtube.ipynb](Youtube.ipynb) | SNAP YouTube communities |
| [Synthetic_Module_Verification.ipynb](Synthetic_Module_Verification.ipynb) | Generated SBM graphs with known communities; no dataset download |

[src/community_detection_utils.py](src/community_detection_utils.py) is the
canonical shared implementation for data loading, curvature, graph
preparation, clustering, evaluation, and plotting. From the repository root it
can be imported with `from src import community_detection_utils as cdu`; the
notebooks add `src` to their import path.
[src/isolated_orc_runner.py](src/isolated_orc_runner.py) and
[src/isolated_orc_worker.py](src/isolated_orc_worker.py) support isolated ORC
execution used by the Facebook and YouTube experiments.

## Data, labels, and outputs

The real-data notebooks download missing files into `data/amazon`,
`data/dblp`, `data/facebook`, or `data/youtube` under the repository root.
Existing files are reused; the download helper checks for their existence, not
their completeness. Facebook also extracts its circles archive under
`data/facebook/`. The `data/` directory is Git-ignored.

Real-data experiments construct benchmark subgraphs and single-label ground
truth from selected communities. In particular, Facebook loads multiple
circle files, selects eligible circles, and assigns overlapping nodes to a
selected circle; its labels are not taken solely from `0.circles`. Consult
each notebook for its selection and overlap-handling settings.

Heatmap figures are written to dataset-specific `*_heatmaps/` directories;
baseline and synthetic experiment outputs are written under
`notebook_output_data/`. Amazon and DBLP output paths are relative to the
kernel's working directory, whereas their dataset paths are anchored at the
repository root. Other saved figures are available under [figures/](figures/).
Generated CSV and TeX files are Git-ignored. Existing notebook outputs and
figures may have been produced by earlier code or settings, so do not assume
they reproduce a current run without checking their provenance.

## Runtime interpretation

The shared Amazon/DBLP heatmap and isolated Facebook/YouTube heatmaps reuse
one ORC flow per LRC pruning level across positive ORC thresholds. A zero ORC
threshold skips flow in these heatmaps. Each cell reports the full
preprocessing time for its configuration, including its shared flow time;
the cell times are not amortized and should not be added to estimate sweep
wall time. Isolated-worker preprocessing excludes worker startup and
serialization.

The legacy combo sensitivity and real-dataset heatmap functions also reuse
LRC scores and ORC flows, but preserve their original behavior of applying
combo flow even at zero ORC pruning. Their per-cell runtime likewise reports
full preprocessing rather than an amortized share. Some baseline comparisons
report preprocessing plus clustering time, so check the metric definition
before comparing runtimes.

## Tests

With the Conda environment activated, run the focused unit tests from the
repository root:

```bash
python -m unittest discover -s tests -v
```

The tests cover sweep and heatmap preparation reuse, notebook dataset paths,
and Facebook's helper-file setup. They do not replace full notebook runs.
