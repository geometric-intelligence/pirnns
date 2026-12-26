# Learning Dynamics local research notebook

Run from the workspace root:

```sh
python3 project_site/serve.py
```

Open http://127.0.0.1:8765/ . The server binds only to loopback and serves only
`project_site/public/`. Nothing is published. Stop with Ctrl-C. Use `--port`
to choose another port. No package installation, build step, or internet
connection is required.

The homepage lists experiments from `public/experiments.json`. Each experiment
gets its own directory under `public/experiments/`, with shared styling and
chart primitives under `public/assets/`. Manuscript pages cover:

- `/experiments/linear-realizations/`: Figure 2, all six panels (seven plots).
- `/experiments/nonlinear-memory/`: Figure 3, loss/modes/geometry plus origin stability (eight plots).
- `/experiments/filtered-cubic/`: filtered-cubic appendix figure (four plots).
- `/experiments/driven-resonator/`: driven-resonator appendix figure (eight plots).
- `/experiments/sparsity-bcl/`: the additional 195-run regularization pilot (four plots).

The homepage shows an automatically exported active-manuscript figure index.
Figure 1 is indexed as an introductory schematic, with its PDF available; it
is not presented as experimental data. Dashboard controls remember their selections in
this browser's local storage. The site reads frozen results; visiting does not
launch training or change scientific outputs.

Refresh the first experiment's results after rerunning its analysis:

```sh
python3 project_site/sync_results.py
```

The scientific source remains in `experiments/sparsity_bcl/`. Data is copied
from `results/dashboard_data.json`, and the CSV from `results/summary.csv`.
All charts use a locally vendored Plotly 2.35.2 bundle, without the chat-only
visualization runtime or remote service calls. Use the HTTP URL, rather than
opening template/source files directly. Every plot has independent X/Y
linear/log selectors, hover values, zoom/pan/reset, and SVG export. Manuscript
panels also export their raw observations as CSV. Log scales leave nonpositive
samples as gaps and report the count; they never shift values or take absolute
values. Plot scale selections persist separately for each page and panel.

Rebuild the manuscript pages from the saved local data:

```sh
python3 project_site/build_paper_pages.py
python3 project_site/verify_paper_pages.py
node project_site/verify_plots.mjs
```

The exporter follows active LaTeX inputs from `main-latex/ICLR_2027/main.tex`
and fails if a new experimental figure has no page mapping. It records source
SHA-256 checksums in `public/data/figure-coverage.json`. It requires NumPy,
SciPy and Matplotlib only when rebuilding, not when serving the site.

Resonator results are preserved in `source_data/resonator.json`. They were
exported read-only from Daisy using the existing Torch environment and
`export_resonator.py`; this local archive allows rebuilding without a remote
connection. The exporter records the checkpoint hashes. It reconstructs mode
trajectories at the available 250-step checkpoints, rather than inventing
denser samples. No retraining was performed.

Browser validation covered homepage navigation, all four rendered charts,
protocol and regularizer changes, fidelity filtering, seed and λ selection,
trajectory and spectrum changes, and chart-driven run selection. No browser
console errors were observed. The original captured preview is `preview.jpg`.
The manuscript-page browser checks also covered all 27 new plots, independent
axis switches, numerical hover labels, seed filtering, and log masking of
signed geometry/impulse data. Numerical checks cover manuscript completeness,
the common PCA projection of fixed points, all 15 cubic splice boundaries,
and the resonator's maximum selected-pole error below 0.006.
