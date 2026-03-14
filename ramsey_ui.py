"""
Graphical UI for the Ramsey Party Problem simulation.
Run with: python ramsey_ui.py
"""
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import List

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox

# Import simulation (same directory)
from ramsey_simulation import (
    run_experiment,
    run_experiment_repeated,
    plot_results,
    plot_proportion_vs_n,
    results_to_aggregated,
    estimate_decay_constant,
    estimate_phase_transition,
)


def parse_k_values(s: str):
    # type: (str) -> List[int]
    """Parse comma- or space-separated integers for k values."""
    out = []
    for part in s.replace(",", " ").split():
        part = part.strip()
        if part.isdigit():
            out.append(int(part))
    return out if out else [3, 4, 5]


def run_simulation_thread(
    params: dict,
    log_queue: queue.Queue,
    result_holder: list,
) -> None:
    """Run the experiment in a background thread; put log lines and final result on queue."""
    try:
        def progress_cb(k: int, n: int, res, n_total_possible, n_total_checked) -> None:
            log_queue.put(
                f"k={k}, n={n}, trials={res.total_trials}, "
                f"P_valid={res.valid_probability:.6g}, "
                f"avg_monochromatic_cliques={res.avg_monochromatic_cliques:.6g} | "
                f"for n={n}: possible=2^{n*(n-1)//2}={n_total_possible}, total_checked={n_total_checked}\n"
            )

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
            )
            results_by_k = all_runs[-1]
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
            )
            aggregated = results_to_aggregated(results_by_k)
            plot_proportion_vs_n(aggregated, output_prefix=prefix, show_error_bars=False)

        # Summary
        log_queue.put("\n--- Summary ---\n")
        for k, results in sorted(results_by_k.items()):
            decay = estimate_decay_constant(results)
            n_crit, slope = estimate_phase_transition(results)
            log_queue.put(
                f"k={k}: decay_constant≈{decay:.4g}, "
                f"phase_transition_n≈{n_crit:.4g}, steepness≈{slope:.4g}\n"
            )

        plot_results(results_by_k, output_prefix=prefix)
        log_queue.put(
            f"\nPlots saved: {prefix}_proportion_vs_n.png, {prefix}_P_valid.png, {prefix}_avg_mono_cliques.png\n"
        )

        result_holder.append((results_by_k, params))
        log_queue.put(("DONE", None))
    except Exception as e:
        log_queue.put(("DONE", str(e)))


class RamseyUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Ramsey Party Problem — Simulation")
        self.root.minsize(520, 420)
        self.root.geometry("640x560")

        self.running = False
        self.log_queue: queue.Queue = queue.Queue()
        self.result_holder: list = []
        self.output_dir = Path(".").resolve()

        self._build_ui()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        # --- Settings ---
        settings = ttk.LabelFrame(main, text="Settings", padding=8)
        settings.pack(fill=tk.X, pady=(0, 8))

        grid = 0

        def row(label: str, widget: tk.Widget, unit: str = "") -> None:
            nonlocal grid
            ttk.Label(settings, text=label + (f" ({unit})" if unit else "")).grid(
                row=grid, column=0, sticky=tk.W, padx=(0, 8), pady=2
            )
            widget.grid(row=grid, column=1, sticky=tk.EW, pady=2)
            grid += 1

        self.k_var = tk.StringVar(value="3, 4, 5")
        row("Clique sizes k", ttk.Entry(settings, textvariable=self.k_var, width=20))

        self.n_min_var = tk.IntVar(value=3)
        row("n min", ttk.Spinbox(settings, from_=2, to=20, width=6, textvariable=self.n_min_var))

        self.n_max_var = tk.IntVar(value=18)
        row("n max", ttk.Spinbox(settings, from_=3, to=25, width=6, textvariable=self.n_max_var))

        self.exhaustive_var = tk.IntVar(value=6)
        row(
            "Exhaustive up to n",
            ttk.Spinbox(settings, from_=2, to=12, width=6, textvariable=self.exhaustive_var),
            "n ≤ this",
        )

        self.trials_var = tk.StringVar(value="100000")
        row("Monte Carlo trials", ttk.Entry(settings, textvariable=self.trials_var, width=12))

        self.num_runs_var = tk.IntVar(value=1)
        row(
            "Number of runs",
            ttk.Spinbox(settings, from_=1, to=100, width=6, textvariable=self.num_runs_var),
            "for error bars",
        )

        self.seed_var = tk.IntVar(value=0)
        row("Random seed", ttk.Spinbox(settings, from_=0, to=999999, width=8, textvariable=self.seed_var))

        self.prefix_var = tk.StringVar(value="ramsey")
        row("Output prefix", ttk.Entry(settings, textvariable=self.prefix_var, width=20))

        settings.columnconfigure(1, weight=1)

        # --- Buttons ---
        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=4)

        self.run_btn = ttk.Button(btn_frame, text="Run simulation", command=self._on_run)
        self.run_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.open_btn = ttk.Button(btn_frame, text="Open output folder", command=self._on_open_folder)
        self.open_btn.pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(main, textvariable=self.status_var).pack(anchor=tk.W)

        # --- Log ---
        log_frame = ttk.LabelFrame(main, text="Log", padding=4)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        self.log = scrolledtext.ScrolledText(
            log_frame, height=14, wrap=tk.WORD, state=tk.DISABLED, font=("Consolas", 10)
        )
        self.log.pack(fill=tk.BOTH, expand=True)

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(3, weight=1)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        self._poll_log()

    def _log(self, msg: str) -> None:
        self.log.config(state=tk.NORMAL)
        self.log.insert(tk.END, msg)
        self.log.see(tk.END)
        self.log.config(state=tk.DISABLED)

    def _poll_log(self) -> None:
        try:
            while True:
                item = self.log_queue.get_nowait()
                if isinstance(item, tuple):
                    if item[0] == "DONE":
                        self.root.after(0, lambda e=item[1]: self._on_run_done(e))
                        break
                else:
                    self.root.after(0, lambda m=item: self._log(m))
        except queue.Empty:
            pass
        self.root.after(100, self._poll_log)

    def _get_params(self) -> dict:
        k_str = self.k_var.get().strip()
        k_values = parse_k_values(k_str)
        try:
            n_min = int(self.n_min_var.get())
        except (ValueError, tk.TclError):
            n_min = 3
        try:
            n_max = int(self.n_max_var.get())
        except (ValueError, tk.TclError):
            n_max = 18
        try:
            exhaustive_max_n = int(self.exhaustive_var.get())
        except (ValueError, tk.TclError):
            exhaustive_max_n = 6
        try:
            trials = int(self.trials_var.get().replace(",", ""))
        except (ValueError, TypeError):
            trials = 100_000
        try:
            num_runs = int(self.num_runs_var.get())
        except (ValueError, tk.TclError):
            num_runs = 1
        if num_runs < 1:
            num_runs = 1
        try:
            seed = int(self.seed_var.get())
        except (ValueError, tk.TclError):
            seed = 0
        prefix = (self.prefix_var.get() or "ramsey").strip()
        return {
            "k_values": k_values,
            "n_min": n_min,
            "n_max": n_max,
            "exhaustive_max_n": exhaustive_max_n,
            "trials": trials,
            "num_runs": num_runs,
            "seed": seed,
            "output_prefix": prefix,
        }

    def _on_run(self) -> None:
        if self.running:
            return
        params = self._get_params()
        if not params["k_values"]:
            messagebox.showwarning("Invalid k", "Enter at least one clique size k (e.g. 3, 4, 5).")
            return
        if params["n_min"] > params["n_max"]:
            messagebox.showwarning("Invalid n", "n min must be ≤ n max.")
            return

        self.running = True
        self.run_btn.config(state=tk.DISABLED)
        self.result_holder.clear()
        self._log("\n--- Run started ---\n")
        self.status_var.set("Running…")

        def run():
            run_simulation_thread(params, self.log_queue, self.result_holder)

        threading.Thread(target=run, daemon=True).start()

    def _on_run_done(self, error) -> None:
        self.running = False
        self.run_btn.config(state=tk.NORMAL)
        if error:
            self.status_var.set("Error.")
            self._log(f"Error: {error}\n")
            messagebox.showerror("Simulation error", error)
        else:
            self.status_var.set("Done. Plots saved.")
            if self.result_holder:
                self.output_dir = Path(".").resolve()

    def _on_open_folder(self) -> None:
        path = self.output_dir
        if sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        elif sys.platform == "win32":
            subprocess.run(["explorer", str(path)], check=False)
        else:
            try:
                subprocess.run(["xdg-open", str(path)], check=False)
            except FileNotFoundError:
                messagebox.showinfo("Open folder", f"Output directory:\n{path}")


def main() -> None:
    root = tk.Tk()
    RamseyUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
