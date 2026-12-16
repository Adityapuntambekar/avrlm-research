"""Build the 2026-12-16 comparison table from saved results only (no model runs).

    python scripts/a4_table.py   -> results/a4/table_v2.json and results/a4/table_v2.md
Rows: SNN (baseline), + init from twin, + multi-level spikes, + distillation, ANN twin.
Columns per T in (1, 2, 4): mIoU, dynamic IoU, split-SNN energy with memory / twin at 32 bit and
8 bit, and / zero-skipping twin (32 and 8 bit). Sources: results/a4/eval_<name>.json and
results/a4/twin_compare.json.
"""
import json

ROWS = [("SNN (baseline)", "base"), ("+ init from twin", "ift"), ("+ multi-level spikes (0-3)", "ml"),
        ("+ distillation (w 0.5, T 2)", "kd")]
TS = ("1", "2", "4")

if __name__ == "__main__":
    tw = json.load(open("results/a4/twin_compare.json"))
    table = []
    for label, name in ROWS:
        r = json.load(open(f"results/a4/eval_{name}.json"))
        e = {(x["T"], x["precision"]): x for x in r["energy"]}
        table.append({"row": label, "source": f"results/a4/eval_{name}.json", "by_T": {T: {
            "miou": r["accuracy"][T]["miou"], "dynamic_iou": r["accuracy"][T]["iou"]["dynamic"],
            "firing_rate": e[(int(T), "fp32")]["mean_firing_rate"],
            "vs_twin_fp32": e[(int(T), "fp32")]["snn_over_twin_dense"], "vs_twin_int8": e[(int(T), "int8")]["snn_over_twin_dense"],
            "vs_zero_skip_twin_fp32": e[(int(T), "fp32")]["snn_over_twin_zero_skip"],
            "vs_zero_skip_twin_int8": e[(int(T), "int8")]["snn_over_twin_zero_skip"]} for T in TS}})
    tz = json.load(open("results/a4/eval_base.json"))["twin_energy_uJ"]
    twin = {"row": "ANN twin", "source": "results/a4/twin_compare.json", "miou": tw["twin"]["miou"],
            "dynamic_iou": tw["twin"]["iou"]["dynamic"], "energy_mem_uJ": tz,
            "zero_skip_over_dense": {p: tz[p]["zero_skip_uJ"] / tz[p]["dense_uJ"] for p in tz}}
    json.dump({"rows": table, "twin": twin}, open("results/a4/table_v2.json", "w"), indent=2)

    f = lambda v: f"{v:.3f}"
    lines = ["| model | T | mIoU | dynamic IoU | firing | E/twin 32b | E/twin 8b | E/zero-skip twin 32b | E/zero-skip twin 8b |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in table:
        for T in TS:
            b = row["by_T"][T]
            lines.append(f"| {row['row']} | {T} | {f(b['miou'])} | {f(b['dynamic_iou'])} | {f(b['firing_rate'])} | "
                         f"{f(b['vs_twin_fp32'])} | {f(b['vs_twin_int8'])} | {f(b['vs_zero_skip_twin_fp32'])} | {f(b['vs_zero_skip_twin_int8'])} |")
    lines.append(f"| ANN twin | - | {f(twin['miou'])} | {f(twin['dynamic_iou'])} | - | 1 | 1 | "
                 f"{f(1 / twin['zero_skip_over_dense']['fp32'])} | {f(1 / twin['zero_skip_over_dense']['int8'])} |")
    open("results/a4/table_v2.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
