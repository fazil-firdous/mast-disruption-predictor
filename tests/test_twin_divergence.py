import numpy as np
import pandas as pd

from scripts import twin_divergence as tv


def test_clusters_join_shared_shots():
    t = pd.DataFrame({"shot_id": [10, 20, 30], "k1": [9, 19, 29], "k2": [8, 9, 27]})
    c = tv.clusters(t)
    assert c[0] == c[1] and c[2] != c[0]


def test_cells_pick_the_bin_in_lead_window():
    leads = np.array([25.0, 20.0, 15.0, 10.0, 5.0])
    case = np.arange(5, dtype=float)[:, None] * np.ones((1, 2))
    ctrl = -case
    a, b = tv.cells([(None, leads, case, ctrl)], (10, 20), 2)
    assert a[0, 0, 0] == 3 and a[0, 1, 0] == 1 and b[1, 1, 0] == -1
    a, _ = tv.cells([(None, leads + 7, case, ctrl)], (10,), 2)  # leads 32..12: bin 12 is in [10, 15)
    assert a[0, 0, 0] == 4


def test_cluster_values_average_within_cluster():
    diff = np.array([[[1.0, 3.0, np.nan, 5.0]]])
    dc = tv.cluster_values(diff, np.array([0, 0, 1, 2]))
    assert dc[0, 0, 0] == 2 and np.isnan(dc[0, 0, 1]) and dc[0, 0, 2] == 5


def test_departure_is_an_anchored_persistent_run():
    t = np.array([[5.0, 4.0, 3.5, 1.0, 6.0], [1.0, 5.0, 5.0, 5.0, 5.0], [5.0, -5.0, 5.0, 5.0, 5.0]])
    d = tv.departure(t, 3.0, (10, 20, 30, 40, 50))
    assert d[0] == (30.0, 1) and np.isnan(d[1][0]) and d[2] == (10.0, 1)


def test_null_flip_threshold_is_sane():
    rng = np.random.default_rng(0)
    dc = rng.normal(0, 1, (3, 4, 200))
    null = tv.max_t_null(dc, n_flips=200)
    crit = np.quantile(null, 0.95)
    assert 2.0 < crit < 4.5


def test_synthetic_families_behave():
    p = tv.synthetic_run("P", 3, n_flips=200, n_clusters=400)
    assert np.isfinite(p.loc[p["signal"] == "s0", "departure_ms"].item())
    assert p.loc[p["signal"] == "s0", "departure_ms"].item() <= tv.ONSET_MS + 10
    d = tv.synthetic_run("D", 3, n_flips=200, n_clusters=400)
    row = d[d["signal"] == "s1"].iloc[0]
    assert row["far_flag"] or np.isfinite(row["placebo_departure_ms"])


def test_run_mast_end_to_end_on_fake_inputs(tmp_path, monkeypatch):
    from scripts import mast_source_audit as msa
    from scripts import twin_differences as td
    from src import config
    rng = np.random.default_rng(1)
    n_sig, collected, rows, t_loss = len(td.SIGNALS), [], [], {}
    grid = np.arange(1100.0, 0.0, -5.0)
    for j in range(90):
        lost, k1, k2 = 30000 + 3 * j + 2, 30000 + 3 * j + 1, 30000 + 3 * j
        case = rng.normal(0, 1, (len(grid), n_sig))
        case[:, 0] += np.clip(1 - grid / 120, 0, None) * 2
        collected.append((None, grid + rng.uniform(0, 5), case, rng.normal(0, 1, (len(grid), n_sig))))
        rows.append({"shot_id": lost, "k1": k1, "k2": k2})
        t_loss[lost] = 0.6
    kept = pd.DataFrame(rows)
    campaign = {r["shot_id"]: ("M8" if i < 70 else "M9") for i, r in enumerate(rows)}
    monkeypatch.setattr(tv, "mast_inputs", lambda: (collected, kept, campaign, t_loss))
    monkeypatch.setattr(tv, "N_FLIPS", 100)
    shots = sorted(set(kept["shot_id"]) | set(kept["k1"]) | set(kept["k2"]))
    et = pd.DataFrame([{"shot_id": s, "time": t, "converged": True} for s in shots for t in np.arange(0, 0.7, 0.01)])
    path = tmp_path / "efm.parquet"
    et.to_parquet(path)
    monkeypatch.setattr(msa, "table_path", lambda: str(path))
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(tv, "MIN_CLUSTERS", 20)
    out = tv.run_mast()
    assert "all campaigns (primary)" in out and "SENSITIVITY: block flips" in out
    assert "EFIT both-reconstructed" in out and "shot-number gaps" in out
    assert (tmp_path / "twin_divergence" / "n_clusters_main_case.csv").exists()


def test_low_power_label_amendment_4():
    assert tv.low_power(1.5) == "low power (skewed)"
    assert tv.low_power(-1.01) == "low power (skewed)"
    assert tv.low_power(0.9) == ""
    assert tv.low_power(float("nan")) == ""


def test_unmatched_input_amendments_9_10(tmp_path):
    assert tv.unmatched_input("pnbi", "first detectable departure 40 ms", {"pnbi"}) == (
        "unmatched input imbalanced over the whole common time (40 ms)")
    assert tv.unmatched_input("prad", "first detectable departure 40 ms", {"pnbi"}) == "first detectable departure 40 ms"
    assert tv.unmatched_input("pnbi", "no departure shown", {"pnbi"}) == "no departure shown"
    assert tv.imbalanced_inputs(str(tmp_path / "missing.csv")) == {"pnbi"}
    path = tmp_path / "balance.csv"
    pd.DataFrame({"variable": ["beam power (window means)", "beam power (window means)",
                               "solenoid current (window means)"],
                  "arm": ["case L-K1", "placebo K1-K2", "case L-K1"], "std_diff": [0.05, 0.5, -0.2]}).to_csv(path)
    assert tv.imbalanced_inputs(str(path)) == {"sol"}
