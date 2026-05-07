"""
Aggregate metrics from all eval runs into a single comparison table.

Walks `outputs/eval_*` looking for `metrics.json`, prints a markdown table
sorted by SSIM, and writes `outputs/results_summary.md`.
"""

from __future__ import annotations

import json
from pathlib import Path


COL_ORDER = ["uv_l1", "ssim_mean", "ssim_median", "psnr_mean", "psnr_median", "n_samples", "mode"]


def main():
    outputs = Path("outputs")
    rows = []
    for d in sorted(outputs.glob("eval_*")):
        mp = d / "metrics.json"
        if not mp.exists():
            continue
        try:
            m = json.loads(mp.read_text())
        except Exception as e:
            print(f"skip {mp}: {e}")
            continue
        m["run"] = d.name.removeprefix("eval_")
        rows.append(m)

    if not rows:
        print("no eval metrics found")
        return

    rows.sort(key=lambda r: r.get("ssim_mean", 0.0), reverse=True)

    header = ["run"] + COL_ORDER
    md_rows = ["| " + " | ".join(header) + " |"]
    md_rows.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        md_rows.append(
            "| "
            + " | ".join(
                f"{r.get(k):.4f}" if isinstance(r.get(k), float) else str(r.get(k, ""))
                for k in header
            )
            + " |"
        )
    table = "\n".join(md_rows)

    print(table)

    out_path = outputs / "results_summary.md"
    out_path.write_text(
        "# Results summary (sorted by SSIM mean)\n\n"
        + table
        + "\n\n"
        + "## Oracle ceiling\n"
        + "GT-UV oracle (perfect UV through the same dewarp pipeline):\n"
        + "- 224×224: SSIM 0.4494, PSNR 11.65 dB (40-sample subset)\n"
        + "- native 512: **SSIM 0.5662**, PSNR 11.27 dB (40-sample subset)\n"
    )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
