## Ramsey Party Problem Simulation

This project implements a computational study of the classical Ramsey-theory “party problem” using Python and NetworkX.

We consider 2‑colorings (red/blue) of the edges of the complete graph \(K_n\). A coloring is **valid** (for a given \(k\)) if it contains **no monochromatic \(K_k\)**, i.e. no \(k\)-vertex clique whose edges are all the same color. For each pair \((n, k)\) we:

- **Exhaustive phase (small n)**: For \(n \leq 7\), enumerate **all** \(2^{\binom{n}{2}}\) colorings exactly and compute:
  - The exact proportion of valid colorings \(P_{\text{valid}}(n, k)\)
  - The exact average number of monochromatic \(K_k\) per coloring
- **Monte Carlo phase (larger n)**: For \(n > 7\), perform Monte Carlo sampling with up to a user-specified number of trials to estimate the same quantities.

We then extract:

- **Decay constant**: an approximate exponential rate at which \(P_{\text{valid}}(n, k)\) decays as \(n\) grows.
- **Phase transition location and steepness**: using a simple logistic fit in \(n\) to approximate the threshold where \(P_{\text{valid}}(n, k)\) drops from near 1 to near 0.

The implementation is designed so that for \(k=3,4\) you can compare with the known Ramsey numbers, and then apply the same methodology to \(k=5\) to explore where \(R(5,5)\) likely lies within its known bounds.

### Installation

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Graphical UI

A desktop UI (Tkinter) lets you set parameters and run the simulation without the command line:

```bash
python ramsey_ui.py
```

Use the **Settings** section to set:

- **Clique sizes k** — comma-separated, e.g. `3, 4, 5`
- **n min / n max** — range of graph sizes
- **Exhaustive up to n** — use full enumeration for n ≤ this value
- **Monte Carlo trials** — number of samples per (n, k) when n is larger
- **Random seed** — for reproducibility
- **Output prefix** — prefix for saved plot filenames

Click **Run simulation** to start; progress and summary statistics appear in the log. When finished, use **Open output folder** to view the generated plots.

### Running the simulation (CLI)

The main script is `ramsey_simulation.py`. Basic usage:

```bash
python ramsey_simulation.py
```

This will:

- Run for \(k = 3, 4, 5\)
- Use \(n \in \{3, \dots, 18\}\)
- Use exhaustive enumeration for \(n \leq 7\)
- Use 100,000 Monte Carlo samples per \((n, k)\) for \(n > 7\)
- Print detailed results per \((n, k)\)
- Print estimated decay constant and phase transition parameters for each \(k\)
- Save two plots:
  - `ramsey_P_valid.png`: \(P_{\text{valid}}(n, k)\) versus \(n\)
  - `ramsey_avg_mono_cliques.png`: average number of monochromatic \(K_k\) versus \(n\)

### Command-line options

You can customize the experiment:

```bash
python ramsey_simulation.py \
  --k 3 4 5 \
  --n-min 3 \
  --n-max 18 \
  --exhaustive-max-n 7 \
  --trials 100000 \
  --seed 0 \
  --output-prefix ramsey
```

- **`--k`**: list of clique sizes \(k\) (default: `3 4 5`)
- **`--n-min`, `--n-max`**: range of \(n\) values (default: `3`, `18`)
- **`--exhaustive-max-n`**: use exhaustive enumeration for \(n \leq\) this value (default: `7`)
- **`--trials`**: Monte Carlo trials per \((n, k)\) when \(n >\) `exhaustive-max-n` (default: `100000`)
- **`--seed`**: random seed for reproducibility (default: `0`)
- **`--output-prefix`**: prefix for plot filenames (default: `ramsey`)

### NetworkX graph representation

Although the simulation core uses efficient NumPy-based colorings, the script includes a helper:

- `demo_networkx_graph(n)` – returns a NetworkX `Graph` representing a random 2‑colored \(K_n\), with edge attribute `color` set to `"red"` or `"blue"`.

You can use this to visualize individual instances of the party problem or integrate into further NetworkX-based analysis.

