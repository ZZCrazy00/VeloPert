"""Aggregate benchmark logs into a CSV summary.

Reads every `benchmark_*.log` under `benchmarks/logs/`, parses the final
"Results for <split>:" or "Final Test Results:" block, and writes
`benchmarks/summary_results.csv`. Paths are resolved relative to this file
so the script works from any CWD.
"""
import os
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Make velopert_utils importable regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from velopert_utils.paths import BENCHMARK_DIR, BENCHMARK_LOGS_DIR


def parse_log(file_path: Path) -> Optional[dict]:
    if not file_path.exists():
        return None

    content = file_path.read_text()
    match = re.search(r"Results for .*?:\n(.*?)$", content, re.DOTALL)
    if not match:
        match = re.search(r"Final Test Results:\n(.*?)$", content, re.DOTALL)
    if not match:
        return None

    results: dict = {}
    for line in match.group(1).strip().split('\n'):
        if ':' in line:
            key, _, val = line.partition(':')
            try:
                results[key.strip()] = float(val.strip())
            except ValueError:
                continue
    return results


def aggregate(log_dir: Path = BENCHMARK_LOGS_DIR,
              output_path: Path = BENCHMARK_DIR / "summary_results.csv") -> None:
    if not log_dir.exists():
        print(f"Log directory not found: {log_dir}")
        return

    all_results = []
    for log_file in sorted(log_dir.iterdir()):
        name = log_file.name
        if not name.endswith(".log"):
            continue
        if not any(tag in name for tag in ("_new", "standard", "cold_cell", "time")):
            continue
        res = parse_log(log_file)
        if res:
            res['Split'] = name.replace("benchmark_", "").replace(".log", "")
            all_results.append(res)

    if not all_results:
        print("No results found in logs.")
        return

    df = pd.DataFrame(all_results)
    cols = ['Split'] + [c for c in df.columns if c != 'Split']
    df = df[cols].sort_values('Split')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Aggregated results saved to {output_path}")
    print("\nSummary Statistics (Mean):")
    print(df.select_dtypes(include=[np.number]).mean())


if __name__ == "__main__":
    aggregate()
