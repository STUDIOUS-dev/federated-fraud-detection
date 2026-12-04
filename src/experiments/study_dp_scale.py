"""Client-level DP at scale: does differential privacy become usable with more clients and client sampling?

Phase E found that client-level DP destroys accuracy with 4 banks: the Gaussian noise on the
average of m clipped updates has std z * C / m, and m = 4 is tiny. Here each of the 4 bank profiles
contributes K clients ("branches": independently generated customer bases of the same size and
fraud behaviour), giving n = 4K clients, and the same DP-FedAvg is run for n = 4, 20, 100, with full
participation and with Poisson client sampling (rate q, which amplifies privacy). Every scenario is
scored on the shared synthetic reference test pool.

Branches rather than shards: splitting the 4 banks' fixed data 25 ways leaves ~640 rows and ~2
frauds per client, and FedAvg then barely learns even without DP (local Adam steps on 2 frauds are
mostly noise and cancel in the average), which would confound the privacy comparison.

Separate from the frozen studies: writes only results/study_dp_scale/ and docs/DP_SCALE_RESULTS.md.

    python -m src.experiments.study_dp_scale --workers 4
    python -m src.experiments.study_dp_scale --only n100 --seeds 42
    python -m src.experiments.study_dp_scale --report-only
"""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.config import load_config
from src.experiments.study import SEEDS, _phase_e_fields, load_runs

OUT_DIR = Path("results/study_dp_scale")
MD_PATH = Path("docs/DP_SCALE_RESULTS.md")
SIZES = (4, 20, 100)                   # clients = 4 bank profiles x K branches
CLIP = {4: 0.5, 20: 0.5, 100: 0.5}     # just below the median honest update norm (0.60-0.64 at every size)
NOISE = (0.5, 1.0, 2.0, 4.0, 8.0)
ROUNDS = 5
SAMPLED = {"n": 100, "q": 0.2, "rounds": 25, "noise": (1.0, 2.0, 4.0, 8.0)}  # same expected client updates as 5 full rounds


def _sc(n, **ov):
    return {"n": n, "overrides": ov}


def build_scenarios() -> dict:
    sc = {}
    for n in SIZES:
        sc[f"fedavg_n{n}"] = _sc(n, aggregation="fedavg")
        sc[f"clip_n{n}"] = _sc(n, aggregation="fedavg", clip_norm=CLIP[n])
        for z in NOISE:
            sc[f"dp_z{z}_n{n}"] = _sc(n, aggregation="fedavg", clip_norm=CLIP[n], dp_noise_multiplier=z)
    n, q, r = SAMPLED["n"], SAMPLED["q"], SAMPLED["rounds"]
    sc[f"clip_n{n}_q{q}"] = _sc(n, aggregation="fedavg", clip_norm=CLIP[n], client_sampling_rate=q, rounds=r)
    for z in SAMPLED["noise"]:
        sc[f"dp_z{z}_n{n}_q{q}"] = _sc(n, aggregation="fedavg", clip_norm=CLIP[n], dp_noise_multiplier=z,
                                       client_sampling_rate=q, rounds=r)
    return sc


_BRANCHES: dict = {}


def branch_clients(cfg, branches_per_bank: int) -> tuple[dict, tuple]:
    """(client_data, global_test) with ``branches_per_bank`` clients per bank profile.

    Branch 0 of each bank is the bank itself (the data of the 4-client federation); branch j > 0 is a
    fresh synthetic federation generated with seed ``seed * 1000 + j`` from the same bank profiles
    (new customers, same size and fraud behaviour). Clients are keyed "bank_x/NN" and are nested:
    the 20-client federation is a subset of the 100-client one. Features are scaled with the
    4-client federation's scaler and every client and size is scored on the same reference test pool.
    Cached per seed (one seed at a time) since generation dominates the cost of a run.
    """
    from src.experiments import framework as fw
    from src.preprocessing import to_xy

    if _BRANCHES.get("seed") != cfg.seed:
        _BRANCHES.clear()
        _BRANCHES["seed"] = cfg.seed
    base, global_test, scaler = fw.build_data(cfg)
    out = {}
    for j in range(branches_per_bank):
        if j not in _BRANCHES:
            if j == 0:
                _BRANCHES[j] = {b: d["train"] for b, d in base.items()}
            else:
                splits = fw._bank_splits(replace(cfg, seed=cfg.seed * 1000 + j))
                _BRANCHES[j] = {b: to_xy(tr, scaler) for b, (tr, _) in splits.items()}
                fw._SPLIT_CACHE.clear()
    for b in base:
        for j in range(branches_per_bank):
            out[f"{b}/{j:02d}"] = {"train": _BRANCHES[j][b], "test": base[b]["test"]}
    return out, global_test


def run_one(name: str, spec: dict, seed: int) -> dict:
    from src.experiments.framework import run_fl_inprocess, seed_everything
    from src.federated.privacy_robustness import rdp_epsilon

    n = spec["n"]
    cfg = replace(load_config(), seed=seed, rounds=ROUNDS)
    for k, v in spec["overrides"].items():
        setattr(cfg, k, v)
    seed_everything(seed)
    client_data, global_test = branch_clients(cfg, n // 4)
    cfg.clients = len(client_data)
    cfg.per_client_eval = False  # branches share their bank's test set; the global pool is what is compared
    t0 = time.time()
    hist, strat, _ = run_fl_inprocess(cfg, client_data, global_test)
    row = {
        "scenario": name, "seed": seed, "kind": "fl", "n_clients": cfg.clients, "overrides": spec["overrides"],
        "global_final": {k: v[-1][1] for k, v in hist.items()},
        "pr_auc_by_round": [v for _, v in hist.get("pr_auc", [])],
        "per_bank_final": {},
        "participants_per_round": [len(v) for v in strat.participating_clients_history.values()],
        "n_test": int(len(global_test[1])), "n_test_pos": int(global_test[1].sum()),
        "seconds": round(time.time() - t0, 1),
    }
    row.update(_phase_e_fields(cfg, strat))
    q = float(getattr(cfg, "client_sampling_rate", 0.0)) or 1.0
    if cfg.dp_noise_multiplier > 0:
        row["privacy"]["sampling_rate"] = q
        row["privacy"]["epsilon_rdp"] = rdp_epsilon(cfg.dp_noise_multiplier, cfg.rounds, q, cfg.dp_delta)
    norms = [v for rd in strat.update_norm_history.values() for v in rd.values()]
    if norms:
        row["update_norm_median"] = float(np.median(norms))
    return row


def _run_job(job):
    import torch
    torch.set_num_threads(1)
    return run_one(*job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--only", default=None, help="regex on scenario name")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="parallel runs (each single-threaded)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs_path = OUT_DIR / "runs.jsonl"
    if not args.report_only:
        done = {(r["scenario"], r["seed"]) for r in load_runs(runs_path)}
        todo = [(n, s, seed) for n, s in build_scenarios().items()
                if not args.only or re.search(args.only, n) for seed in args.seeds if (n, seed) not in done]
        todo.sort(key=lambda j: (j[2], -j[1]["n"]))  # by seed, so workers reuse generated branches
        print(f"{len(todo)} runs to do ({len(done)} already done)", flush=True)
        if args.workers > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(args.workers) as pool:
                _write_rows(pool.imap_unordered(_run_job, todo), runs_path, len(todo))
        else:
            _write_rows((run_one(*job) for job in todo), runs_path, len(todo))
    from src.experiments.study_dp_scale_report import write_report
    write_report(runs_path, MD_PATH)


def _write_rows(rows, runs_path, total):
    for i, row in enumerate(rows, 1):
        with open(runs_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{i}/{total}] {row['scenario']} seed={row['seed']} "
              f"pr_auc={row['global_final'].get('pr_auc'):.4f} ({row['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
