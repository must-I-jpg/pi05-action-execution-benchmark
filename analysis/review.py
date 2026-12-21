"""Check the published aggregates and reproduce paired success comparisons."""
import argparse
import csv
import json
from pathlib import Path

from .metrics import holm, mcnemar_exact

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
METHODS = {"sync": "SYNC", "async": "ASYNC", "rtc": "RTC", "post_ema": "EMA", "tcs": "TCS"}


def require(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent summary: {label}")


def table(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check():
    record = json.loads((DATA / "outcomes.json").read_text(encoding="utf-8"))
    groups = record["by_task"]
    tasks = ("spatial", "long")
    total = groups["all"]
    n = record["paired_blocks"]
    require(n == 40 and len(METHODS)*n == record["formal_episodes"] == 200, "design")
    require(all(g.keys() == METHODS.keys() for g in groups.values()), "methods")
    fields = ("n", "success", "ticks", "holds", "calls")
    for m in METHODS:
        for t in tasks:
            a = groups[t][m]
            require(a["n"] == n//2 and 0 <= a["success"] <= a["n"], (m, t, "count"))
            require(0 < a["holds"] <= a["ticks"] <= 520*a["n"], (m, t, "clock"))
            require(0 < a["calls"] <= a["ticks"], (m, t, "calls"))
        for key in fields:
            value = sum(groups[t][m][key] for t in tasks)
            require(total[m][key] == value, (m, key))

    rows = table("metrics.csv")
    metrics = {(r["method"], r["task"]): r for r in rows}
    require(len(rows) == len(metrics) == 15, "metric rows")
    for m in METHODS:
        row = metrics[m, "all"]
        p50, p95, peak = [float(row[k]) for k in ("call_p50_ms", "call_p95_ms", "call_max_ms")]
        require(0 < p50 <= p95 <= peak, (m, "latencies"))
        for key in ("jerk_matched_m_s3", "jerk_full_m_s3"):
            # Task and pooled means were rounded independently to one decimal place.
            avg = sum(float(metrics[m, t][key]) for t in tasks) / len(tasks)
            require(abs(avg - float(row[key])) <= 0.10001, (m, key))

    progress = table("long_progress.csv")
    require({r["method"] for r in progress} == set(METHODS) and len(progress) == 5, "long rows")
    for r in progress:
        m = r["method"]
        require(int(r["trials"]) == groups["long"][m]["n"], (m, "trials"))
        both = int(r["final_both"])
        require(both == groups["long"][m]["success"], (m, "goal conjunction"))
        require(both <= int(r["final_inside"]) <= int(r["ever_inside"]) <= int(r["trials"]), m)
        require(both <= int(r["final_closed"]) <= int(r["trials"]), m)

    primary = {}
    for r in table("paired.csv"):
        m, ref = r["method"], r["reference"]
        a, b = int(r["method_only"]), int(r["reference_only"])
        common = total[m]["success"] - a
        require(common == total[ref]["success"] - b and 0 <= common <= n-a-b, (m, ref))
        require(min(a, b) >= 0, (m, ref, "discordant pairs"))
        key = "jerk_matched_m_s3"
        diff = float(metrics[m, "all"][key]) - float(metrics[ref, "all"][key])
        require(abs(diff - float(r["jerk_diff_m_s3"])) <= 0.15001, (m, ref, "jerk"))
        if r["scope"] == "primary":
            require(ref == "sync" and m not in primary, (m, "family"))
            primary[m] = mcnemar_exact(a, b)
        else:
            require((m, ref, r["scope"]) == ("rtc", "post_ema", "exploratory"), "contrast")
    require(set(primary) == set(METHODS) - {"sync"}, "primary contrasts")
    return groups, metrics, primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="also regenerate figures/overview.svg")
    args = parser.parse_args()
    groups, metrics, primary = check()
    total = groups["all"]
    print("Method  Spatial   Long   Overall  Matched J   Full J   P50 ms    RPCs")
    for m, name in METHODS.items():
        r = metrics[m, "all"]
        counts = [f"{groups[t][m]['success']}/{groups[t][m]['n']}" for t in ("spatial", "long", "all")]
        print(f"{name:<8}{counts[0]:>6}{counts[1]:>8}{counts[2]:>9}"
              f"{r['jerk_matched_m_s3']:>11}{r['jerk_full_m_s3']:>9}"
              f"{r['call_p50_ms']:>9}{total[m]['calls']:>8}")
    print("\nPaired comparisons with SYNC (two-sided exact McNemar)")
    for m, adjusted in zip(primary, holm(list(primary.values()))):
        print(f"{METHODS[m]:<6} raw p = {primary[m]:.5f}    Holm p = {adjusted:.5f}")
    print("\nRTC vs ASYNC, from rounded aggregates")
    for key in ("jerk_matched_m_s3", "jerk_full_m_s3", "call_p50_ms"):
        ratio = float(metrics["rtc", "all"][key]) / float(metrics["async", "all"][key])
        print(f"{key}: {ratio - 1:+.1%}")
    if args.plot:
        from .plot import render
        render(ROOT / "figures" / "overview.svg", METHODS, total, metrics)


if __name__ == "__main__":
    main()
