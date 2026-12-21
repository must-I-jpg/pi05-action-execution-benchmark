"""Optional local audit of the original LIBERO files. Requires NumPy and the archive.

Read-only. Checks recorded goals, time steps, matching, the outcome totals
and discordant pairs. Does not step a simulator or execute the policy.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .review import DATA, METHODS, require, table


def audit(base):
    import numpy as np

    expected = json.loads((DATA / "outcomes.json").read_text(encoding="utf-8"))
    raw = (base / "protocol.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    require(sha == expected["protocol_sha"] == (base / "protocol.sha256").read_text().strip(),
            "protocol checksum")
    protocol = json.loads(raw)
    jobs = [e for e in protocol["episodes"] if e["cohort"] == "formal"]
    with (base / "analysis_full_v1" / "episodes.csv").open(newline="", encoding="utf-8") as f:
        references = [r for r in csv.DictReader(f) if r["cohort"] == "formal"]
    refs = {r["run_id"]: r for r in references}
    require(len(refs) == len(references) == len(jobs) == 200, "episode index")
    require(set(refs) == {e["run_id"] for e in jobs}, "run identifiers")
    groups = defaultdict(dict)
    for job in jobs:
        key = job["run_id"]
        out = base / "results" / key
        r = json.loads((out / "result.json").read_text(encoding="utf-8"))
        ref = refs[key]
        require(all(r[k] == v for k, v in job.items()) and r["protocol_sha256"] == sha, "job")
        require(r["operational_clean"] and r["native_outcome_known"] and not r["cleanup_errors"],
                "run status")
        calls = len(r["timing"])
        require(r["model_requests_started"] == r["model_requests_completed"] == calls, "requests")
        require(r["physics_advances_during_delay_replay"] and not r["wallclock_async"], "clock")
        task, index = r["task_key"], r["initial_index"]
        spec = protocol["tasks"][task]
        initial = np.load(out / "initial_state.npy", allow_pickle=False)
        digest = hashlib.sha256(initial.tobytes()).hexdigest()
        require(r["initial_state_sha256"] == spec["initial_sha256"][str(index)] == digest, "state")
        require(r["actual_prompt"] == spec["prompt"], "instruction")
        with np.load(out / "trajectory.npz", allow_pickle=False) as d:
            goals = d["goals"]
            require(np.array_equal(goals[:, :-1].all(axis=1), goals[:, -1]), "goal conjunction")
            passed = bool(goals[-1, -1])
            require(passed == r["success"] == bool(int(ref["success"])), "outcome")
            require(not goals[:-1, -1].any(), "early stop")
            n = int(r["policy_actions"])
            require(n == int(ref["physical_ticks"]) and (passed or n == job["max_policy_steps"]),
                    "tick budget")
            require(d["actions"].shape == (n, 7) and np.isfinite(d["actions"]).all(), "commands")
            require(len(goals) == len(d["sim_time"]) == n + 1, "length")
            require(np.allclose(np.diff(d["sim_time"]), 0.05, atol=1e-6, rtol=0), "simulation time")
            holds = int(d["hold"].sum())
            require(holds == r["hold_ticks"] == int(ref["hold_ticks"]), "hold time")
            require(len(d["rpc_latencies"]) == calls, "RPCs")

        block = groups[task, index]
        method = r["condition"]
        require(method in METHODS and method not in block, "method")
        block[method] = r

    require(len(groups) == expected["paired_blocks"], "number of pairs")
    for block in groups.values():
        require(block.keys() == METHODS.keys(), "matched methods")
        for key in ("initial_state_sha256", "environment_seed", "policy_seed",
                    "actual_prompt", "initial_input_sha"):
            require(all(r[key] == block["sync"][key] for r in block.values()), key)
        # Rollouts may end at different ticks. Compare only shared request indices.
        for packet in zip(*(r["timing"] for r in block.values())):
            require(len({c["noise_sha256"] for c in packet}) == 1, "noise pairing")

    for task, totals in expected["by_task"].items():
        for m in METHODS:
            runs = [b[m] for (t, _), b in groups.items() if t == task or task == "all"]
            actual = dict(n=len(runs), success=sum(int(r["success"]) for r in runs),
                          holds=sum(r["hold_ticks"] for r in runs),
                          ticks=sum(int(r["policy_actions"]) for r in runs),
                          calls=sum(len(r["timing"]) for r in runs))
            require(actual == totals[m], (task, m))

    for r in table("paired.csv"):
        m, ref = r["method"], r["reference"]
        pairs = [(b[m]["success"], b[ref]["success"]) for b in groups.values()]
        require(pairs.count((True, False)) == int(r["method_only"]), (m, ref, "method only"))
        require(pairs.count((False, True)) == int(r["reference_only"]), (m, ref, "ref only"))
    print("Matched 200 archived rollouts, 40 blocks and all five paired contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory containing protocol.json and results/")
    audit(parser.parse_args().archive)
