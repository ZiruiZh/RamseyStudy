import argparse
import math
import random
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend; safe when plotting from a background thread
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
try:
    import queue
    import threading
    import tkinter as tk
    from tkinter import ttk, scrolledtext, messagebox
except Exception:  # pragma: no cover - GUI may not be available
    tk = None
    ttk = None
    scrolledtext = None
    messagebox = None
    queue = None
    threading = None


Coloring = np.ndarray  # shape (n, n), entries in {0, 1}


def total_possible_colorings(n: int) -> int:
    """Total number of 2-edge-colorings of K_n: 2^(n choose 2)."""
    return 2 ** (n * (n - 1) // 2)


@dataclass
class RamseyResult:
    n: int
    k: int
    total_trials: int
    valid_count: int
    avg_monochromatic_cliques: float

    @property
    def valid_probability(self) -> float:
        if self.total_trials == 0:
            return float("nan")
        return self.valid_count / self.total_trials


def all_k_cliques_indices(n: int, k: int) -> np.ndarray:
    """
    Precompute all k-subsets of {0, ..., n-1} as an array of shape (num_cliques, k).
    """
    from itertools import combinations

    cliques = np.array(list(combinations(range(n), k)), dtype=int)
    return cliques


def count_monochromatic_cliques(coloring: Coloring, k: int, cliques: np.ndarray) -> int:
    """
    Count the number of monochromatic K_k cliques in a 2-colored complete graph.

    coloring[i, j] is 0 or 1 for i != j, and 0 on the diagonal (ignored).
    """
    n = coloring.shape[0]
    assert coloring.shape == (n, n)

    count = 0
    for clique in cliques:
        # Extract the submatrix for this clique
        sub = coloring[np.ix_(clique, clique)]
        # Consider only the upper triangle (i < j)
        # Two possibilities: all 0 or all 1
        # We can check via min/max on the strict upper triangle.
        upper = sub[np.triu_indices(k, k=1)]
        if upper.size == 0:
            continue
        if np.all(upper == 0) or np.all(upper == 1):
            count += 1
    return count


def random_coloring(n: int, rng: random.Random) -> Coloring:
    """
    Generate a random 2-coloring of K_n: symmetric matrix with 0/1 off-diagonal.
    """
    mat = np.zeros((n, n), dtype=np.int8)
    for i in range(n):
        for j in range(i + 1, n):
            c = rng.randint(0, 1)
            mat[i, j] = c
            mat[j, i] = c
    return mat


def iterate_all_colorings(n: int):
    """
    Exhaustive iterator over all 2-colorings of K_n.

    Represent each coloring by an integer from 0 to 2^m - 1, where m = n*(n-1)/2
    is the number of edges. Bit t corresponds to edge index t in a fixed order.
    """
    from itertools import combinations

    edges: List[Tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            edges.append((i, j))
    m = len(edges)
    num_colorings = 1 << m

    for mask in range(num_colorings):
        mat = np.zeros((n, n), dtype=np.int8)
        for edge_index, (u, v) in enumerate(edges):
            bit = (mask >> edge_index) & 1
            mat[u, v] = bit
            mat[v, u] = bit
        yield mat


def simulate_for_n_k(
    n: int,
    k: int,
    exhaustive_max_n: int,
    monte_carlo_trials: int,
    rng: random.Random,
    step_callback: Optional[Callable[[int, int], None]] = None,
) -> RamseyResult:
    """
    Run either exhaustive or Monte Carlo simulation for given n, k.
    If step_callback(checked, total) is provided, it is called periodically
    as graphs are checked so the UI can show live progress.
    """
    cliques = all_k_cliques_indices(n, k)

    total_trials = 0
    valid_count = 0
    total_mono_cliques = 0

    if n <= exhaustive_max_n:
        num_colorings = total_possible_colorings(n)
        step_every = max(1, num_colorings // 150)  # ~150 live updates per run
        for coloring in iterate_all_colorings(n):
            total_trials += 1
            if step_callback and (total_trials % step_every == 0 or total_trials == num_colorings):
                step_callback(total_trials, num_colorings)
            c = count_monochromatic_cliques(coloring, k, cliques)
            total_mono_cliques += c
            if c == 0:
                valid_count += 1
    else:
        total = monte_carlo_trials
        step_every = max(1, total // 150)  # ~150 live updates per run
        for i in range(monte_carlo_trials):
            coloring = random_coloring(n, rng)
            total_trials += 1
            if step_callback and (total_trials % step_every == 0 or total_trials == total):
                step_callback(total_trials, total)
            c = count_monochromatic_cliques(coloring, k, cliques)
            total_mono_cliques += c
            if c == 0:
                valid_count += 1

    avg_mono = total_mono_cliques / total_trials if total_trials > 0 else float("nan")

    return RamseyResult(
        n=n,
        k=k,
        total_trials=total_trials,
        valid_count=valid_count,
        avg_monochromatic_cliques=avg_mono,
    )


def run_experiment(
    k_values: List[int],
    n_min: int = 3,
    n_max: int = 18,
    exhaustive_max_n: int = 6,
    monte_carlo_trials: int = 100_000,
    seed: int = 0,
    progress_callback: Optional[Callable[..., None]] = None,
    step_callback: Optional[Callable[[int, int, int, int], None]] = None,
) -> Dict[int, List[RamseyResult]]:
    """
    Run the full experiment for a range of k and n.
    Returns a dict: k -> list of RamseyResult in increasing n.
    If progress_callback is provided, it is called after each (k, n) with
    (k, n, result, n_total_possible, n_total_checked).
    If step_callback is provided, it is called periodically during each (k, n) run
    with (k, n, checked, total) so the UI can show live progress.
    """
    rng = random.Random(seed)
    results_by_k: Dict[int, List[RamseyResult]] = {}
    n_checked: Dict[int, int] = {}  # n -> total graphs checked so far for this n

    for k in k_values:
        k_results: List[RamseyResult] = []
        for n in range(n_min, n_max + 1):
            def make_step_cb(k_inner: int, n_inner: int):
                def step_cb(checked: int, total: int):
                    if step_callback is not None:
                        step_callback(k_inner, n_inner, checked, total)
                return step_cb

            res = simulate_for_n_k(
                n=n,
                k=k,
                exhaustive_max_n=exhaustive_max_n,
                monte_carlo_trials=monte_carlo_trials,
                rng=rng,
                step_callback=make_step_cb(k, n) if step_callback else None,
            )
            k_results.append(res)
            n_checked[n] = n_checked.get(n, 0) + res.total_trials
            n_possible = total_possible_colorings(n)
            print(
                f"k={k}, n={n}, trials={res.total_trials}, "
                f"P_valid={res.valid_probability:.6g}, "
                f"avg_monochromatic_cliques={res.avg_monochromatic_cliques:.6g} | "
                f"for n={n}: possible=2^{n*(n-1)//2}={n_possible}, total_checked={n_checked[n]}"
            )
            if progress_callback is not None:
                progress_callback(k, n, res, n_possible, n_checked[n])
        results_by_k[k] = k_results

    return results_by_k


def estimate_decay_constant(results: List[RamseyResult]) -> float:
    """
    Very simple exponential decay fit on the tail of P_valid(n, k).
    We fit log P_valid ~ a + b n, and return -b as the decay constant.

    Only uses points where 0 < P_valid < 1.
    """
    xs: List[float] = []
    ys: List[float] = []

    for r in results:
        p = r.valid_probability
        if 0 < p < 1:
            xs.append(r.n)
            ys.append(math.log(p))

    if len(xs) < 2:
        return float("nan")

    # Linear regression in closed form
    x_arr = np.array(xs, dtype=float)
    y_arr = np.array(ys, dtype=float)
    x_mean = x_arr.mean()
    y_mean = y_arr.mean()
    denom = ((x_arr - x_mean) ** 2).sum()
    if denom == 0:
        return float("nan")
    b = ((x_arr - x_mean) * (y_arr - y_mean)).sum() / denom
    decay_constant = -b
    return decay_constant


def estimate_phase_transition(results: List[RamseyResult]) -> Tuple[float, float]:
    """
    Estimate the location and steepness of the phase transition of P_valid(n, k).

    We approximate P_valid(n, k) by a logistic curve in n and use the two points
    with P closest to 0.25 and 0.75 to estimate center and slope.

    Returns (n_critical, slope), where a larger slope means a steeper transition.
    If estimation fails, returns (nan, nan).
    """
    # Collect (n, P) with non-trivial probabilities
    data = []
    for r in results:
        p = r.valid_probability
        if 0 < p < 1:
            data.append((r.n, p))
    if len(data) < 2:
        return float("nan"), float("nan")

    # Find points closest to 0.25 and 0.75
    n_vals, p_vals = zip(*data)
    n_vals = np.array(n_vals, dtype=float)
    p_vals = np.array(p_vals, dtype=float)

    idx_25 = int(np.argmin(np.abs(p_vals - 0.25)))
    idx_75 = int(np.argmin(np.abs(p_vals - 0.75)))

    n1, p1 = n_vals[idx_25], p_vals[idx_25]
    n2, p2 = n_vals[idx_75], p_vals[idx_75]

    if p1 == p2:
        return float("nan"), float("nan")

    # Logistic model: p = 1 / (1 + exp(-a (n - n0)))
    # Solve approximately using two points.
    # From p = 1 / (1 + e^{-a(n-n0)}) => logit(p) = a(n - n0)
    # So a = (logit(p2) - logit(p1)) / (n2 - n1)
    # and n0 = n1 - logit(p1)/a
    def logit(p: float) -> float:
        return math.log(p / (1 - p))

    try:
        l1 = logit(p1)
        l2 = logit(p2)
    except ValueError:
        return float("nan"), float("nan")

    if n2 == n1:
        return float("nan"), float("nan")

    a = (l2 - l1) / (n2 - n1)
    if a == 0:
        return float("nan"), float("nan")
    n0 = n1 - l1 / a
    return n0, abs(a)


def plot_results(results_by_k: Dict[int, List[RamseyResult]], output_prefix: str = "ramsey"):
    """
    Plot P_valid(n, k) for each k and save to disk.
    Also plot the average number of monochromatic cliques.
    """
    # Probability curves
    plt.figure(figsize=(8, 5))
    for k, results in sorted(results_by_k.items()):
        ns = [r.n for r in results]
        ps = [r.valid_probability for r in results]
        plt.plot(ns, ps, marker="o", label=f"k={k}")
    plt.xlabel("n")
    plt.ylabel("P_valid(n, k)")
    plt.title("Proportion of 2-colorings of K_n with no monochromatic K_k")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_P_valid.png", dpi=200)
    plt.close()

    # Average monochromatic cliques
    plt.figure(figsize=(8, 5))
    for k, results in sorted(results_by_k.items()):
        ns = [r.n for r in results]
        avg_cs = [r.avg_monochromatic_cliques for r in results]
        plt.plot(ns, avg_cs, marker="o", label=f"k={k}")
    plt.xlabel("n")
    plt.ylabel("Average # monochromatic K_k")
    plt.title("Average number of monochromatic K_k in random 2-colorings of K_n")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_avg_mono_cliques.png", dpi=200)
    plt.close()


# Aggregated stats per (k, n): list of (n, mean_p, min_p, max_p)
AggregatedByK = Dict[int, List[Tuple[int, float, float, float]]]


def run_experiment_repeated(
    num_runs: int,
    k_values: List[int],
    n_min: int,
    n_max: int,
    exhaustive_max_n: int,
    monte_carlo_trials: int,
    base_seed: int,
    progress_callback: Optional[Callable[..., None]] = None,
    step_callback: Optional[Callable[[int, int, int, int], None]] = None,
) -> Tuple[AggregatedByK, List[Dict[int, List[RamseyResult]]]]:
    """
    Run the full experiment num_runs times (seeds base_seed, base_seed+1, ...).
    Returns (aggregated_by_k, list_of_results).
    aggregated_by_k[k] = list of (n, mean_p, min_p, max_p) for each n.
    """
    all_runs: List[Dict[int, List[RamseyResult]]] = []
    for run_idx in range(num_runs):
        results_by_k = run_experiment(
            k_values=k_values,
            n_min=n_min,
            n_max=n_max,
            exhaustive_max_n=exhaustive_max_n,
            monte_carlo_trials=monte_carlo_trials,
            seed=base_seed + run_idx,
            progress_callback=progress_callback,
            step_callback=step_callback,
        )
        all_runs.append(results_by_k)

    # Aggregate: for each k, each n index -> mean, min, max of valid_probability
    aggregated: AggregatedByK = {}
    for k in k_values:
        n_vals = list(range(n_min, n_max + 1))
        agg_list = []
        for i, n in enumerate(n_vals):
            ps = [run[k][i].valid_probability for run in all_runs]
            mean_p = sum(ps) / len(ps)
            min_p = min(ps)
            max_p = max(ps)
            agg_list.append((n, mean_p, min_p, max_p))
        aggregated[k] = agg_list
    return aggregated, all_runs


def results_to_aggregated(results_by_k: Dict[int, List[RamseyResult]]) -> AggregatedByK:
    """Convert a single run's results to AggregatedByK (mean = min = max = valid_probability)."""
    return {
        k: [(r.n, r.valid_probability, r.valid_probability, r.valid_probability) for r in results]
        for k, results in results_by_k.items()
    }


def plot_proportion_vs_n(
    aggregated_by_k: AggregatedByK,
    output_prefix: str = "ramsey",
    show_error_bars: bool = True,
):
    """
    Plot proportion of successful (valid) graphs vs n.
    y = proportion of 2-colorings with no monochromatic K_k, x = n.
    When show_error_bars is True and there is variation (min != max), draw vertical bars from min to max.
    """
    plt.figure(figsize=(8, 5))
    for k, points in sorted(aggregated_by_k.items()):
        ns = [p[0] for p in points]
        mean_ps = [p[1] for p in points]
        min_ps = [p[2] for p in points]
        max_ps = [p[3] for p in points]
        if show_error_bars and any(mn != mx for mn, mx in zip(min_ps, max_ps)):
            # Asymmetric error: lower = mean - min, upper = max - mean
            yerr_lo = [mean_ps[i] - min_ps[i] for i in range(len(ns))]
            yerr_hi = [max_ps[i] - mean_ps[i] for i in range(len(ns))]
            plt.errorbar(
                ns, mean_ps,
                yerr=[yerr_lo, yerr_hi],
                marker="o", label=f"k={k}", capsize=3,
            )
        else:
            plt.plot(ns, mean_ps, marker="o", label=f"k={k}")
    plt.xlabel("n")
    plt.ylabel("Proportion of successful (valid) graphs")
    plt.title("Proportion of 2-colorings of K_n with no monochromatic K_k")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_proportion_vs_n.png", dpi=200)
    plt.close()


def demo_networkx_graph(n: int, seed: int = 0) -> nx.Graph:
    """
    Create a single random colored K_n as a NetworkX graph, mainly to
    illustrate the graph-based representation of the 'party problem'.
    """
    rng = random.Random(seed)
    G = nx.complete_graph(n)
    for u, v in G.edges():
        color = "red" if rng.randint(0, 1) == 0 else "blue"
        G[u][v]["color"] = color
    return G


def _parse_k_values(s):
    out = []
    for part in (s or "").replace(",", " ").split():
        part = part.strip()
        if part.isdigit():
            out.append(int(part))
    return out


def _run_simulation_thread(params, log_queue, result_holder):
    try:
        def progress_cb(k_val, n_val, res, n_total_possible, n_total_checked):
            log_queue.put(
                f"k={k_val}, n={n_val}, trials={res.total_trials}, "
                f"P_valid={res.valid_probability:.6g}, "
                f"avg_monochromatic_cliques={res.avg_monochromatic_cliques:.6g} | "
                f"for n={n_val}: possible=2^{n_val*(n_val-1)//2}={n_total_possible}, total_checked={n_total_checked}\n"
            )

        def step_cb(k_val, n_val, checked, total):
            log_queue.put(("STEP", k_val, n_val, checked, total))

        num_runs = params.get("num_runs", 1)
        prefix = params["output_prefix"]

        if num_runs > 1:
            log_queue.put(f"Running {num_runs} repeated runs for error bars...\n")
            aggregated, all_runs = run_experiment_repeated(
                num_runs=num_runs,
                k_values=params["k_values"],
                n_min=params["n_min"],
                n_max=params["n_max"],
                exhaustive_max_n=params["exhaustive_max_n"],
                monte_carlo_trials=params["trials"],
                base_seed=params["seed"],
                progress_callback=progress_cb,
                step_callback=step_cb,
            )
            results_by_k = all_runs[-1]  # use last run for summary and other plots
            plot_proportion_vs_n(aggregated, output_prefix=prefix, show_error_bars=True)
        else:
            results_by_k = run_experiment(
                k_values=params["k_values"],
                n_min=params["n_min"],
                n_max=params["n_max"],
                exhaustive_max_n=params["exhaustive_max_n"],
                monte_carlo_trials=params["trials"],
                seed=params["seed"],
                progress_callback=progress_cb,
                step_callback=step_cb,
            )
            aggregated = results_to_aggregated(results_by_k)
            plot_proportion_vs_n(aggregated, output_prefix=prefix, show_error_bars=False)

        log_queue.put("\n--- Summary ---\n")
        for k_val, results in sorted(results_by_k.items()):
            decay = estimate_decay_constant(results)
            n_crit, slope = estimate_phase_transition(results)
            log_queue.put(
                f"k={k_val}: decay_constant≈{decay:.4g}, "
                f"phase_transition_n≈{n_crit:.4g}, steepness≈{slope:.4g}\n"
            )
        plot_results(results_by_k, output_prefix=prefix)
        log_queue.put(
            f"\nPlots saved: {prefix}_proportion_vs_n.png, {prefix}_P_valid.png, {prefix}_avg_mono_cliques.png\n"
        )
        result_holder.append(True)
        log_queue.put(("DONE", None))
    except Exception as e:
        log_queue.put(("DONE", str(e)))


def _show_single_page_gui():
    """
    One window with all settings and a Run button. Runs simulation in a background
    thread and streams progress to a log on the same page.
    """
    if tk is None or ttk is None or scrolledtext is None or messagebox is None:
        return None
    if queue is None or threading is None:
        return None

    root = tk.Tk()
    root.title("Ramsey simulation")
    root.minsize(420, 380)
    root.geometry("520x480")

    main = ttk.Frame(root, padding=12)
    main.pack(fill=tk.BOTH, expand=True)

    settings = ttk.LabelFrame(main, text="Settings", padding=8)
    settings.pack(fill=tk.X, pady=(0, 8))

    row = 0

    def add_row(label, widget, unit=""):
        nonlocal row
        ttk.Label(settings, text=label + (f" ({unit})" if unit else "")).grid(
            row=row, column=0, sticky=tk.W, padx=(0, 10), pady=3
        )
        widget.grid(row=row, column=1, sticky=tk.EW, pady=3)
        row += 1

    k_var = tk.StringVar(value="3, 4, 5")
    add_row("Clique sizes k", ttk.Entry(settings, textvariable=k_var, width=18))

    n_min_var = tk.StringVar(value="3")
    add_row("n min", ttk.Entry(settings, textvariable=n_min_var, width=8))

    n_max_var = tk.StringVar(value="18")
    add_row("n max", ttk.Entry(settings, textvariable=n_max_var, width=8))

    exhaustive_var = tk.StringVar(value="6")
    add_row("Exhaustive up to n", ttk.Entry(settings, textvariable=exhaustive_var, width=8), "n ≤ this")

    trials_var = tk.StringVar(value="100000")
    add_row("Monte Carlo trials", ttk.Entry(settings, textvariable=trials_var, width=12))

    num_runs_var = tk.StringVar(value="1")
    add_row("Number of runs", ttk.Entry(settings, textvariable=num_runs_var, width=8), "for error bars")

    seed_var = tk.StringVar(value="0")
    add_row("Random seed", ttk.Entry(settings, textvariable=seed_var, width=10))

    prefix_var = tk.StringVar(value="ramsey")
    add_row("Output prefix", ttk.Entry(settings, textvariable=prefix_var, width=16))

    settings.columnconfigure(1, weight=1)

    run_btn = ttk.Button(main, text="Run simulation")
    run_btn.pack(pady=6)

    progress_var = tk.StringVar(value="Progress: —")
    progress_label = ttk.Label(main, textvariable=progress_var, font=("Consolas", 11))
    progress_label.pack(anchor=tk.W, pady=(2, 0))

    status_var = tk.StringVar(value="Ready.")
    ttk.Label(main, textvariable=status_var).pack(anchor=tk.W)

    log_frame = ttk.LabelFrame(main, text="Log", padding=4)
    log_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
    log_text = scrolledtext.ScrolledText(log_frame, height=12, wrap=tk.WORD, state=tk.DISABLED, font=("Consolas", 9))
    log_text.pack(fill=tk.BOTH, expand=True)

    log_queue = queue.Queue()
    result_holder = []
    running = [False]  # use list so inner function can mutate

    def log(msg):
        log_text.config(state=tk.NORMAL)
        log_text.insert(tk.END, msg)
        log_text.see(tk.END)
        log_text.config(state=tk.DISABLED)

    def get_params():
        k_vals = _parse_k_values(k_var.get())
        if not k_vals:
            return None, "Enter at least one clique size k (e.g. 3, 4, 5)."
        try:
            n_min = int(n_min_var.get().strip())
        except ValueError:
            return None, "n min must be an integer."
        try:
            n_max = int(n_max_var.get().strip())
        except ValueError:
            return None, "n max must be an integer."
        if n_min > n_max:
            return None, "n min must be ≤ n max."
        try:
            exhaustive_max_n = int(exhaustive_var.get().strip())
        except ValueError:
            exhaustive_max_n = 6
        try:
            trials = int(trials_var.get().strip().replace(",", ""))
        except ValueError:
            trials = 100_000
        try:
            num_runs = int(num_runs_var.get().strip())
        except ValueError:
            num_runs = 1
        if num_runs < 1:
            num_runs = 1
        try:
            seed = int(seed_var.get().strip())
        except ValueError:
            seed = 0
        prefix = (prefix_var.get() or "ramsey").strip()
        return {
            "k_values": k_vals,
            "n_min": n_min,
            "n_max": n_max,
            "exhaustive_max_n": exhaustive_max_n,
            "trials": trials,
            "num_runs": num_runs,
            "seed": seed,
            "output_prefix": prefix,
        }, None

    def on_run():
        if running[0]:
            return
        params, err = get_params()
        if err:
            messagebox.showwarning("Invalid settings", err)
            return
        running[0] = True
        run_btn.config(state=tk.DISABLED)
        result_holder.clear()
        progress_var.set("Progress: starting…")
        log("\n--- Run started ---\n")
        status_var.set("Running…")

        def run():
            _run_simulation_thread(params, log_queue, result_holder)

        threading.Thread(target=run, daemon=True).start()

    def poll_log():
        try:
            while True:
                item = log_queue.get_nowait()
                if isinstance(item, tuple):
                    if item[0] == "DONE":
                        def finish(e=item[1]):
                            running[0] = False
                            run_btn.config(state=tk.NORMAL)
                            progress_var.set("Progress: —")
                            if e:
                                status_var.set("Error.")
                                log(f"Error: {e}\n")
                                messagebox.showerror("Simulation error", str(e))
                            else:
                                status_var.set("Done. Plots saved.")
                        root.after(0, finish)
                        break
                    if item[0] == "STEP":
                        _, k_s, n_s, checked, total = item
                        root.after(0, lambda k=k_s, n=n_s, c=checked, t=total: progress_var.set(f"Progress: k={k}, n={n} — {c} / {t}"))
                else:
                    root.after(0, lambda m=item: log(m))
        except queue.Empty:
            pass
        root.after(100, poll_log)

    run_btn.config(command=on_run)
    root.after(100, poll_log)

    main.columnconfigure(0, weight=1)
    main.rowconfigure(3, weight=1)
    log_frame.columnconfigure(0, weight=1)
    log_frame.rowconfigure(0, weight=1)
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    root.mainloop()
    return "shown"


def main():
    # If no command-line arguments, show single-page GUI with all settings.
    if len(sys.argv) == 1:
        if _show_single_page_gui() == "shown":
            return

    parser = argparse.ArgumentParser(
        description=(
            "Monte Carlo and exhaustive simulation for Ramsey-type 'party problem'. "
            "Computes P_valid(n, k) for 2-colorings of K_n avoiding monochromatic K_k."
        )
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[3, 4, 5],
        help="List of clique sizes k to analyze (default: 3 4 5).",
    )
    parser.add_argument(
        "--n-min",
        type=int,
        default=3,
        help="Minimum n (inclusive), default 3.",
    )
    parser.add_argument(
        "--n-max",
        type=int,
        default=18,
        help="Maximum n (inclusive), default 18.",
    )
    parser.add_argument(
        "--exhaustive-max-n",
        type=int,
        default=6,
        help="Use exhaustive enumeration for n <= this value, Monte Carlo above it (default 6).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=100_000,
        help="Monte Carlo trials per (n, k) for n > exhaustive-max-n (default 100000).",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=1,
        help="Number of repeated runs for error bars on proportion vs n plot (default 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="ramsey",
        help="Prefix for output plot filenames.",
    )

    args = parser.parse_args()

    if args.num_runs > 1:
        print(f"Running {args.num_runs} repeated runs for error bars...")
        aggregated, all_runs = run_experiment_repeated(
            num_runs=args.num_runs,
            k_values=args.k,
            n_min=args.n_min,
            n_max=args.n_max,
            exhaustive_max_n=args.exhaustive_max_n,
            monte_carlo_trials=args.trials,
            base_seed=args.seed,
        )
        results_by_k = all_runs[-1]
        plot_proportion_vs_n(aggregated, output_prefix=args.output_prefix, show_error_bars=True)
    else:
        results_by_k = run_experiment(
            k_values=args.k,
            n_min=args.n_min,
            n_max=args.n_max,
            exhaustive_max_n=args.exhaustive_max_n,
            monte_carlo_trials=args.trials,
            seed=args.seed,
        )
        aggregated = results_to_aggregated(results_by_k)
        plot_proportion_vs_n(aggregated, output_prefix=args.output_prefix, show_error_bars=False)

    # Estimate and print decay constants and phase transitions
    print("\nSummary statistics:")
    for k, results in sorted(results_by_k.items()):
        decay = estimate_decay_constant(results)
        n_crit, slope = estimate_phase_transition(results)
        print(
            f"k={k}: decay_constant≈{decay:.4g}, "
            f"phase_transition_n≈{n_crit:.4g}, steepness≈{slope:.4g}"
        )

    # Produce plots
    plot_results(results_by_k, output_prefix=args.output_prefix)
    print(f"Plots saved: {args.output_prefix}_proportion_vs_n.png, {args.output_prefix}_P_valid.png, {args.output_prefix}_avg_mono_cliques.png")


if __name__ == "__main__":
    main()

