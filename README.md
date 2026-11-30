# Seeing a graph: one t-SNE gradient with Barnes–Hut, in parallel

Christos Triantafyllidis (AEM 11373) — Parallel & Distributed Computer Systems 2026, Homework 1.
Assignment: [AUTh-CSAL/graph-t-sne](https://github.com/AUTh-CSAL/graph-t-sne).

The program computes one t-SNE gradient, `4 (F_attr − F_rep)`, for a graph `W` at the positions `Y0`:
the attraction along the edges with a sparse × dense kernel, and the repulsion among all pairs with a
Barnes–Hut walk on a quadtree. There are four versions — sequential, Pthreads, OpenMP and OpenCilk —
that give bit-identical results for any number of threads.

- Report: [`report/report.pdf`](report/report.pdf)
- Slides: [`slides/graph-tsne-talk.pptx`](slides/graph-tsne-talk.pptx)
- Raw measurements: [`results/`](results/)

## Results (AMD Ryzen 7 5700X, 8 cores / 16 threads)

| Graph | n | nnz | 1 thread | 16 threads (OpenMP) | Speedup |
|---|---|---|---|---|---|
| k49_norm_10NN | 38,547 | 0.62 M | 0.135 s | 0.019 s | 7.3× |
| com-Amazon | 334,863 | 1.85 M | 0.778 s | 0.098 s | 8.0× |
| coPapersDBLP | 540,486 | 30.5 M | 2.02 s | 0.30 s | 6.7× |

At θ = 0.5 the error of `F_rep` against the reference is below 9 × 10⁻³ and that of `Z` below
5.1 × 10⁻³ on all three graphs. On k49, Barnes–Hut is 27× (1 thread) to 30× (16 threads) faster than
the direct O(n²) sum.

## Build and run

The environment is set up by `env/setup.sh` (Ubuntu 24.04: gcc, matio, OpenCilk).

```bash
make                                   # tsne_seq, tsne_omp, tsne_pth, tsne_cilk
./tsne_omp data/k49_norm_10NN -t 16    # one gradient, timed per phase, checked against the reference
bash scripts/bench.sh all              # every measurement of the report -> results/*.csv
python3 scripts/plots.py               # figures and tables of the report
```

Options of `tsne_<version> data/<graph>`:

| Option | Meaning |
|---|---|
| `-t P` | number of threads (default: all hardware threads) |
| `-L L` | quadtree depth, a 2^L × 2^L grid of leaves (default: ⌈log₄(n/4)⌉) |
| `-theta X` | opening angle (default 0.5) |
| `-r R` | repetitions; each phase reports its fastest run (default 5) |
| `-direct` | also time the exact O(n²) repulsion |
| `-o DIR` | save β, F_attr, F_rep, Z to `DIR/<graph>-<version>.mat` |
| `-cmp FILE` | compare with results saved by another version |
| `-csv FILE` | append the timings to a CSV file |
| `-crossover FILE` | time Barnes–Hut and the direct sum on growing subsets of the points |

## Code

| File | Contents |
|---|---|
| `src/kernels.h` | the work for one row, point, leaf or chunk; shared by all versions |
| `src/seq.c`, `omp.c`, `pth.c`, `cilk.c` | the four versions: only how the work is split among threads differs |
| `src/tree.c` | quadtree memory and geometry |
| `src/main.c` | reading, timing per phase, checks, output |
| `starter/` | the reader for the `.mat` files, from the assignment |

### Phases

1. **P.** For each row, bisection on β so that the entropy of p_{j|i} is log min(u, dᵢ), using
   log(w/w_max) ≤ 0 so that nothing overflows; uniform rows skip it. Then p_ij = (p_{j|i} + p_{i|j}) / 2n,
   finding (j, i) by binary search in row j.
2. **Attraction.** F_i = Σ_j p_ij / (1 + d_ij²) · (y_i − y_j) over the neighbors of i: a sparse × dense
   (n × 2) product, O(nnz), with column indices stored as int32.
3. **Quadtree.** Fixed depth L; level l is an array of 4^l cells in Morton (Z) order, so the children of
   cell c are 4c … 4c+3. A stable parallel counting sort orders the points by leaf, so the points of any
   cell are contiguous. Centers of mass are computed from the leaves upward, one level at a time.
4. **Walk.** For each point, an explicit stack from the root; a cell counts as one body when
   diag² < θ² · dist²; at a leaf, points are added one by one, skipping the point itself. Points are
   walked in Morton order, in chunks of 256.
5. **Gradient.** 4 (F_attr − F_rep).

### Parallelization

| Phase | OpenMP | Pthreads | OpenCilk |
|---|---|---|---|
| P, attraction | `schedule(dynamic, 256)` over rows | chunks taken from a shared atomic counter | `cilk_for` over chunks, work stealing |
| Tree build | one block of points per thread, `single` for the scan | one thread per block | `cilk_for` over blocks |
| Centers of mass | one parallel loop per level (small levels sequential) | same, threads per level | same, `cilk_for` per level |
| Walk | `schedule(dynamic, 1)` over chunks of 256 points | shared counter | `cilk_for` over chunks |

Z is summed per chunk and then over the chunks in order, chunk sizes are fixed, and the code is compiled
with `-ffp-contract=off`, so all four versions give the same bits for any thread count.

OpenCilk reads `CILK_NWORKERS` when its runtime starts, before `main`; `backend_init` in `cilk.c`
therefore sets the variable and restarts the program if it does not already match `-t`, then checks the
worker count.
