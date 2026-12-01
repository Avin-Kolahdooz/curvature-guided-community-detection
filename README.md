# Geometry-Enhanced Community Detection on Facebook Ego Network  
*LRC, ORC, and Hybrid LRC+ORC Curvature Models*

---

## Overview

This repository contains a full pipeline for curvature-based community detection on the **SNAP Facebook Ego Network**.  
The project evaluates and compares three methods:

1. **LRC-Only**  
   Lower Ricci Curvature is computed for every edge, low-curvature edges are pruned, and Louvain is applied.

2. **ORC-Only**  
   Ollivier–Ricci Curvature + Ricci Flow is applied to the full graph, followed by curvature-based pruning.

3. **Hybrid LRC + ORC (Proposed Method)**  
   First sparsify using LRC → then run ORC/Ricci Flow only on the reduced graph.  
   This hybrid strategy aims to:
   - reduce ORC runtime  
   - increase accuracy relative to LRC-only  
   - remain faster than full ORC  

Ground-truth labels come from `0.circles`, enabling precise ARI/NMI evaluation.

---

## Shared utility

The canonical implementation is `src/community_detection_utils.py`. From the
repository root, use `from src import community_detection_utils as cdu`; the
notebooks add `src` to their import path. The old root-level module has been
removed.

## Heatmap runtime

The shared Amazon/DBLP heatmap and the isolated YouTube heatmap reuse one ORC
flow per LRC pruning level across positive ORC thresholds. A zero ORC
threshold still skips flow. Each cell reports the full preprocessing time for
its configuration, including the shared flow time; these per-cell times are
not the wall time of the entire sweep. YouTube's reported preprocessing time
excludes worker startup and serialization.

The legacy combo sensitivity and real-dataset heatmap functions reuse LRC
scores and ORC flows as well. Unlike the shared pruning heatmap, they still
apply combo flow at zero ORC pruning, preserving their original behavior. Their
per-cell runtime continues to report full preprocessing rather than an
amortized share of the sweep.

---

## 📁 Files in This Repository

- **face_book_lrc,_orc,_combined_lrc_+_orc.py**  
  Full implementation of:
  - Data loading  
  - LRC computation  
  - ORC (Sinkhorn) + Ricci Flow  
  - Sparsification  
  - Hyperparameter sweeps  
  - Final evaluation & comparison  

- **facebook_combined.txt**  
  Raw Facebook edge list from SNAP (if present).

---
Best LRC-only:   ARI=0.059, NMI=0.259, time=0.085s
ORC-only:        ARI=0.190, NMI=0.401, time=183.766s
Hybrid (best):   ARI=0.087, NMI=0.288, time=120.410s

Improvements:
+11% NMI vs LRC-only
+47% ARI vs LRC-only
34% faster than ORC-only
