# Copyright IBM Corporation 2026
# SPDX-License-Identifier: MIT

import os
import re
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent.resolve()
RESULTS_DIR = BASE_DIR / "results"
# Direct artifact output path
ARTIFACT_DIR = Path("/Users/prasadnitinpansare/.gemini/antigravity-ide/brain/1ddc9304-4350-4ed1-90b1-a0e91ffb05eb")

# Create plot dir in artifact directory
(ARTIFACT_DIR).mkdir(parents=True, exist_ok=True)

# Test function descriptions
DESCRIPTIONS = {
    "sphere": "Sphere function: Convex, unimodal, smooth, and symmetric.",
    "rosenbrock": "Rosenbrock function: Non-convex, unimodal, narrow parabolic valley (hard valley to follow).",
    "griewank": "Griewank function: Highly multi-modal with many regularly distributed local minima.",
    "cigar": "Cigar function: Ill-conditioned quadratic function (highly stretched ellipsoid)."
}

def analyze():
    print("Analyzing benchmark results...")
    
    # 1. Read all results
    files = list(RESULTS_DIR.glob("*.csv"))
    if not files:
        print("No CSV files found in benchmarks/results/!")
        return

    # Parse filename pattern: {func_name}_{dim}d_{opt_name}.csv
    data = {}
    for f in files:
        m = re.match(r"^([a-zA-Z0-9_\-]+)_(\d+)d_([a-zA-Z0-9_\-]+)\.csv$", f.name)
        if not m:
            continue
        func, dim_str, opt = m.groups()
        dim = int(dim_str)
        
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"Error reading {f.name}: {e}")
            continue
            
        # Find the column containing function_value
        val_cols = [col for col in df.columns if "function_value" in col]
        if not val_cols:
            print(f"Could not find function_value column in {f.name}. Available: {list(df.columns)}")
            continue
        val_col = val_cols[0]
        
        # Clean data (ensure numeric, drop NaNs)
        df[val_col] = pd.to_numeric(df[val_col], errors='coerce')
        df = df.dropna(subset=[val_col]).reset_index(drop=True)
        
        # If empty
        if len(df) == 0:
            print(f"No valid measurement rows in {f.name}")
            continue
            
        # Calculate running best
        df["best_so_far"] = df[val_col].cummin()
        
        key = (func, dim)
        if key not in data:
            data[key] = {}
        data[key][opt] = df
        
    # 2. Generate plots and compile report data
    report_lines = []
    report_lines.append("# Black-Box Optimization Performance Comparison")
    report_lines.append("\nThis report compares the performance of different black-box optimization algorithms running on classic test functions in both 3D and 5D using the `ado` framework.")
    
    for (func, dim), opts in sorted(data.items()):
        title = f"{func.capitalize()} ({dim}D)"
        print(f"Generating plot for {title}...")
        
        plt.figure(figsize=(10, 6))
        
        best_vals = {}
        for opt_name, df in opts.items():
            eval_indices = range(1, len(df) + 1)
            plt.plot(eval_indices, df["best_so_far"], label=opt_name.upper(), linewidth=2)
            best_vals[opt_name] = df[val_col].min()
            
        plt.title(f"Convergence Comparison on {title}", fontsize=14)
        plt.xlabel("Function Evaluations", fontsize=12)
        plt.ylabel("Best Value Found (Running Min)", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=11)
        
        # Determine scale
        # If there are huge values, log scale makes sense
        y_max = max(df["best_so_far"].max() for df in opts.values())
        y_min = min(df["best_so_far"].min() for df in opts.values())
        if y_max / (y_min + 1e-9) > 100 and y_min >= 0:
            plt.yscale('log')
            
        plot_filename = f"plot_{func}_{dim}d.png"
        plot_path = ARTIFACT_DIR / plot_filename
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Add to report
        report_lines.append(f"\n## {title}")
        report_lines.append(f"*{DESCRIPTIONS.get(func, '')}*")
        report_lines.append(f"\n### Convergence Plot")
        report_lines.append(f"![Convergence Curve for {title}](./{plot_filename})")
        
        report_lines.append(f"\n### Final Performance Summary")
        report_lines.append("| Optimizer | Final Best Value | Evaluations |")
        report_lines.append("| :--- | :--- | :--- |")
        for opt_name in sorted(best_vals.keys()):
            evals = len(opts[opt_name])
            report_lines.append(f"| **{opt_name.upper()}** | {best_vals[opt_name]:.6f} | {evals} |")
            
        # Analysis note
        best_opt = min(best_vals, key=best_vals.get)
        report_lines.append(f"\n*Analysis: **{best_opt.upper()}** achieved the best result on this function.*")
        report_lines.append("\n---")
        
    # Write report file
    report_path = ARTIFACT_DIR / "benchmark_results.md"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
        
    print(f"Analysis completed successfully! Report generated at: {report_path}")

if __name__ == "__main__":
    analyze()
