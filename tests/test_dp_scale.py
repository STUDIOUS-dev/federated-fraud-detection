"""Tests for the DP-at-scale study: RDP accountant, Poisson client sampling, the DP-FedAvg
fixed-denominator estimator, sharding into sub-clients and the report."""
import math

import numpy as np
import pytest
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from src.config import load_config
from src.experiments import study_dp_scale as sds
from src.experiments.study_dp_scale_report import render
from src.experiments.study_report import aggregate
from src.federated import privacy_robustness as pr
from src.federated.client import _client_index
from src.federated.server import get_strategy
from src.feature_engineering import BASE_FEATURES

N_FEAT = len(BASE_FEATURES)
OK = Status(Code.OK, "")


class _Proxy:
    def __init__(self, cid):
        self.cid = cid


def _strategy(**kw):
    cfg = load_config()
    cfg.rounds = 2
    for k, v in kw.items():
        setattr(cfg, k, v)
    X = np.zeros((4, N_FEAT), np.float32)
    y = np.array([0, 1, 0, 1], np.float32)
    return get_strategy(cfg, X, y, N_FEAT)


def _results(s, deltas, cids):
    g = s._global
    gflat = pr.flatten(g)
    return [(_Proxy(c), FitRes(status=OK, parameters=ndarrays_to_parameters(pr.unflatten(gflat + d, g)),
                                num_examples=100, metrics={"cid": c})) for c, d in zip(cids, deltas)]


# ------------------------------------------------------------------ accountant
def _rdp_quadrature(z, q, a):
    """Renyi divergence D_a((1-q)N(0,z^2) + qN(1,z^2) || N(0,z^2)) by numerical integration."""
    x = np.linspace(-40 * z - 1, 40 * z + 2, 400_001)
    dx = x[1] - x[0]
    base = np.exp(-x ** 2 / (2 * z * z)) / (z * math.sqrt(2 * math.pi))
    ratio = (1 - q) + q * np.exp((2 * x - 1) / (2 * z * z))
    return math.log(np.sum(base * ratio ** a) * dx) / (a - 1)


@pytest.mark.parametrize("z,q,a", [(1.0, 0.2, 8), (2.0, 0.2, 32), (0.8, 0.05, 4), (1.0, 1.0, 6)])
def test_rdp_epsilon_matches_numerical_integration(z, q, a):
    rounds, delta = 7, 1e-5
    expected = rounds * _rdp_quadrature(z, q, a) + math.log(1 / delta) / (a - 1)
    assert pr.rdp_epsilon(z, rounds, q, delta, orders=(a,)) == pytest.approx(expected, rel=1e-4)


def test_rdp_epsilon_behaviour():
    assert math.isinf(pr.rdp_epsilon(0.0, 5))
    # full participation: the zCDP bound up to integer-order rounding
    for z, r in ((1.0, 5), (2.0, 25), (4.0, 5)):
        e, zc = pr.rdp_epsilon(z, r), pr.zcdp_epsilon(z, r)
        assert e == pytest.approx(zc, rel=0.01)
    # sampling amplifies privacy; more noise and fewer rounds help
    assert pr.rdp_epsilon(1.0, 25, 0.2) < pr.rdp_epsilon(1.0, 25, 1.0)
    assert pr.rdp_epsilon(2.0, 25, 0.2) < pr.rdp_epsilon(1.0, 25, 0.2)
    assert pr.rdp_epsilon(1.0, 10, 0.2) < pr.rdp_epsilon(1.0, 25, 0.2)
    with pytest.raises(ValueError):
        pr.rdp_epsilon(1.0, 5, 0.0)


def test_noise_std_uses_expected_participants():
    assert pr.gaussian_noise_std(2.0, 0.5, 4) == pytest.approx(0.25)
    assert pr.gaussian_noise_std(1.0, 1.0, 0.5) == pytest.approx(1.0)  # never below one client
    assert pr.gaussian_noise_std(1.0, 1.0, 20.0) == pytest.approx(0.05)


# ------------------------------------------------------------------ sampling and estimator
def test_client_sampling_is_poisson_and_seeded():
    s = _strategy(clip_norm=1.0, client_sampling_rate=0.2, clients=100)
    picks = [s.select_participants(list(range(100)), r) for r in range(1, 201)]
    assert picks[0] == _strategy(clip_norm=1.0, client_sampling_rate=0.2, clients=100) \
        .select_participants(list(range(100)), 1)
    sizes = np.array([len(p) for p in picks])
    assert 18 < sizes.mean() < 22 and sizes.std() > 2  # Binomial(100, 0.2), not fixed size
    tiny = _strategy(clip_norm=1.0, client_sampling_rate=0.01, clients=4)
    assert any(len(tiny.select_participants([0, 1, 2, 3], r)) == 0 for r in range(1, 50))


def test_default_selection_is_unchanged():
    s = _strategy()
    assert s.select_participants([0, 1, 2, 3], 1) == [0, 1, 2, 3]


def test_sampled_aggregate_divides_by_expected_participants():
    s = _strategy(clip_norm=10.0, client_sampling_rate=0.5, clients=4)
    n = pr.flatten(s._global).size
    g0 = pr.flatten(s._global)
    d = np.full(n, 0.01)
    agg, _ = s.aggregate_fit(1, _results(s, [d, d], ["bank_a", "bank_b"]), [])
    assert np.allclose(pr.flatten(parameters_to_ndarrays(agg)) - g0, d, atol=1e-6)  # 2d / (0.5*4)
    g1 = pr.flatten(s._global)
    agg, _ = s.aggregate_fit(2, _results(s, [d], ["bank_c"]), [])
    assert np.allclose(pr.flatten(parameters_to_ndarrays(agg)) - g1, d / 2, atol=1e-6)  # d / 2


def test_empty_sample_gives_noise_only_or_no_update():
    s = _strategy(clip_norm=0.5, client_sampling_rate=0.5, clients=4, dp_noise_multiplier=1.0)
    g0 = pr.flatten(s._global)
    agg, _ = s.aggregate_fit(1, [], [])
    step = pr.flatten(parameters_to_ndarrays(agg)) - g0
    assert step.std() == pytest.approx(pr.gaussian_noise_std(1.0, 0.5, 2.0), rel=0.15)
    s = _strategy(clip_norm=0.5, client_sampling_rate=0.5, clients=4)
    assert s.aggregate_fit(1, [], [])[0] is None


def test_sampling_validation():
    with pytest.raises(ValueError):
        _strategy(client_sampling_rate=0.2)  # no clipping
    with pytest.raises(ValueError):
        _strategy(client_sampling_rate=0.2, clip_norm=1.0, aggregation="fedmedian")
    with pytest.raises(ValueError):
        _strategy(client_sampling_rate=0.2, clip_norm=1.0, dropout_rate=0.25)


# ------------------------------------------------------------------ sharding and study
def test_branch_clients_are_nested_and_share_the_test_pool(monkeypatch):
    from src.experiments import framework as fw
    cfg = load_config()
    cfg.n_customers_per_bank = 12
    cfg.transactions_per_customer = 10
    sds._BRANCHES.clear()
    small, gt_small = sds.branch_clients(cfg, 1)
    big, gt_big = sds.branch_clients(cfg, 3)
    base, gt, _ = fw.build_data(cfg)
    assert list(small) == [f"{b}/00" for b in base] and len(big) == 12 and list(big)[:2] == ["bank_a/00", "bank_a/01"]
    for b in base:
        assert np.array_equal(big[f"{b}/00"]["train"][0], base[b]["train"][0])  # branch 0 is the bank
        assert not np.array_equal(big[f"{b}/01"]["train"][0][:5], big[f"{b}/02"]["train"][0][:5])
        assert big[f"{b}/02"]["test"][0] is not None and np.array_equal(big[f"{b}/02"]["test"][0], base[b]["test"][0])
    assert np.array_equal(gt_big[0], gt[0]) and np.array_equal(gt_small[1], gt[1])


def test_client_index_is_unique_for_shards_and_unchanged_for_banks():
    assert [_client_index(b) for b in ("bank_a", "bank_b", "bank_c", "bank_d")] == [0, 1, 2, 3]
    ids = [_client_index(f"{b}/{s:02d}") for b in ("bank_a", "bank_b", "bank_c", "bank_d") for s in range(25)]
    assert len(set(ids)) == 100 and min(ids) > 3


def test_scenarios_and_report_render():
    sc = sds.build_scenarios()
    assert len(sc) == len(sds.SIZES) * (2 + len(sds.NOISE)) + 1 + len(sds.SAMPLED["noise"])
    assert all(v["overrides"].get("dp_noise_multiplier", 0) == 0 or v["overrides"].get("clip_norm")
               for v in sc.values())
    runs = []
    for name, spec in sc.items():
        for seed in (42, 43):
            z = spec["overrides"].get("dp_noise_multiplier", 0)
            q = spec["overrides"].get("client_sampling_rate", 1.0)
            r = {"scenario": name, "seed": seed, "kind": "fl", "overrides": spec["overrides"],
                 "global_final": {"pr_auc": 0.3 - 0.01 * z, "roc_auc": 0.9, "recall_at_fpr1": 0.4},
                 "per_bank_final": {}, "n_test": 100, "n_test_pos": 10, "update_norm_median": 0.5,
                 "participants_per_round": [spec["n"]]}
            if z:
                r["privacy"] = {"epsilon_rdp": pr.rdp_epsilon(z, 5, q)}
            runs.append(r)
    md = render(aggregate(runs), runs)
    assert "Client-level DP at scale" in md and "n = 100" in md and "ε=" in md
