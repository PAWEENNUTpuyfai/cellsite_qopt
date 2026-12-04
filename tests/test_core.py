"""ทดสอบความถูกต้องของแกนกลาง:  python -m pytest -q"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qcellopt.channel import compute_channel  # noqa: E402
from qcellopt.classical import run_baseline  # noqa: E402
from qcellopt.config import load_config  # noqa: E402
from qcellopt.encoding import ENCODINGS, build_qubo  # noqa: E402
from qcellopt.network import build_network  # noqa: E402
from qcellopt.problem import build_problem  # noqa: E402
from qcellopt.quantum import make_ansatz  # noqa: E402
from qcellopt.utils import bits_from_index  # noqa: E402


def small_problem(*overrides):
    # ใช้สูตร analytic (tr38901_uma, NLOS) ซึ่งให้ค่าเท่ากับ ns-3 UMa/NLOS แต่ไม่ต้องเรียก WSL/ns-3
    cfg = load_config(None, ["channel.model=3gpp_analytic", *overrides])
    net = build_network(cfg)
    compute_channel(cfg, net, ".")
    return cfg, build_problem(cfg, net)


@pytest.mark.parametrize("name", ["one_hot", "unary", "binary"])
@pytest.mark.parametrize("L", [2, 3, 4, 5])
def test_encode_decode_roundtrip(name, L):
    enc = ENCODINGS[name](3, L)
    for ch in itertools.product(range(L), repeat=3):
        assert list(enc.decode(enc.encode(ch))) == list(ch)


@pytest.mark.parametrize("name", ["one_hot", "unary", "binary"])
def test_validity_penalty_zero_only_on_valid(name):
    from qcellopt.qubo import QUBO
    L = 3
    enc = ENCODINGS[name](1, L)
    q = QUBO()
    q.new_vars(enc.labels())
    enc.add_validity_penalty(q, 0, 1.0)
    X = bits_from_index(np.arange(1 << q.n), q.n)
    v = q.values(X)
    valid = enc.decode_batch(X)[:, 0] >= 0
    assert np.allclose(v[valid], 0) and np.all(v[~valid] > 0)


@pytest.mark.parametrize("name", ["one_hot", "unary"])
def test_value_affine_exact(name):
    enc = ENCODINGS[name](2, 4)
    vals = np.array([1.0, 5.0, 2.0, 9.0])
    for k in range(4):
        x = enc.encode([k, 0])
        coeffs, c0 = enc.value_affine(0, vals)
        assert np.isclose(sum(a * x[qb] for qb, a in coeffs.items()) + c0, vals[k])


def test_ising_matches_qubo():
    _, pr = small_problem()
    qubo, _, _ = build_qubo(pr, {"name": "one_hot"})
    h, J, off = qubo.to_ising()
    X = bits_from_index(np.random.default_rng(0).integers(0, 1 << qubo.n, 50), qubo.n)
    Z = 1 - 2 * X
    e = Z @ h + sum(v * Z[:, i] * Z[:, j] for (i, j), v in J.items()) + off
    assert np.allclose(e, qubo.values(X))


def test_milp_equals_brute_force():
    cfg, pr = small_problem("experiment.seed=3", "network.random.azimuth_jitter_deg=20")
    a = run_baseline("brute_force", pr, cfg["classical"], {})
    b = run_baseline("milp", pr, cfg["classical"], {})
    assert a.feasible == b.feasible
    if a.feasible:
        assert np.isclose(a.cost, b.cost)


def test_default_qubo_ground_state_is_optimum():
    cfg, pr = small_problem()
    ref = run_baseline("brute_force", pr, cfg["classical"], {})
    qubo, enc, _ = build_qubo(pr, cfg["encoding"])
    x, _, _ = qubo.exact_minimum()
    assert np.isclose(pr.cost(enc.decode(x))[0], ref.cost)


@pytest.mark.parametrize("mixer", ["x", "xy_ring", "xy_full"])
def test_numpy_qaoa_matches_qiskit(mixer):
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector
    cfg, pr = small_problem("network.random.n_sites=1")
    qubo, enc, _ = build_qubo(pr, {"name": "one_hot"})
    an = make_ansatz("qaoa", qubo, enc, 2, {"qaoa": {"mixer": mixer}})
    th = np.array([0.4, 1.1, 0.3, 0.7])
    p_np = an.numpy_probs(th)
    p_qk = Statevector(an.circuit(th, measure=False)).probabilities()
    assert np.allclose(p_np, p_qk, atol=1e-8)


# ---------------------------------------------------------------- ส่วนเชื่อม ns-3 (ไม่ต้องมี ns-3)
def test_ns3_files_roundtrip(tmp_path):
    from qcellopt.ns3 import export_scenario, load_gain_csv
    cfg = load_config(None, ["channel.model=3gpp_analytic"])
    net = build_network(cfg)
    compute_channel(cfg, net, tmp_path)
    sites, ues = export_scenario(net, tmp_path)
    import pandas as pd
    s = pd.read_csv(sites)
    assert np.allclose((90 - s.azimuth_deg) % 360, s.orientation_deg_ns3)
    assert list(pd.read_csv(ues).serving_sector) == list(net.serving)
    U, n = net.gain.shape
    Ui, Si = np.meshgrid(np.arange(U), np.arange(n), indexing="ij")
    pd.DataFrame(dict(ue_id=Ui.ravel(), sector_id=Si.ravel(), gain_db=10 * np.log10(net.gain).ravel())
                 ).to_csv(tmp_path / "gain.csv", index=False)
    assert np.allclose(load_gain_csv(tmp_path / "gain.csv", net), net.gain)


def test_lte_resource_blocks():
    from qcellopt.ns3.validate import n_rb_for
    assert [n_rb_for(b) for b in (1.4e6, 5e6, 10e6, 20e6)] == [6, 25, 50, 100]


def test_channel_fallback_when_ns3_missing(tmp_path):
    cfg = load_config(None, ["channel.model=ns3_run", "channel.fallback=3gpp_analytic",
                             "channel.ns3.launcher=native", "channel.ns3.ns3_root=" + str(tmp_path / "no-ns3")])
    net = build_network(cfg)
    compute_channel(cfg, net, tmp_path)
    assert net.meta["channel_model"] == "3gpp_analytic" and "channel_fallback" in net.meta


# ---------------------------------------------------------------- ns-3 จริง (ข้ามถ้าเครื่องไม่มี ns-3)
def _ns3_or_skip(cfg):
    from qcellopt.ns3 import get_runner
    from qcellopt.utils import NotConfigured
    try:
        r = get_runner(cfg["channel"]["ns3"])
        r.ensure_program()
    except (NotConfigured, RuntimeError, OSError) as e:
        pytest.skip(f"ไม่มี ns-3: {e}")


@pytest.mark.ns3
def test_ns3_gain_matches_analytic_uma(tmp_path):
    ov = ["network.random.layout=hex", "network.random.n_sites=3", "network.random.sectors_per_site=3",
          "network.random.isd_m=500", "network.test_points.mode=random", "channel.antenna.use_vertical=true"]
    cfg_a = load_config(None, ov + ["channel.model=3gpp_analytic", "channel.pathloss=tr38901_uma"])
    cfg_n = load_config(None, ov + ["channel.model=ns3_run", "channel.fallback=null"])
    _ns3_or_skip(cfg_n)
    a, b = build_network(cfg_a), build_network(cfg_n)
    compute_channel(cfg_a, a, tmp_path)
    compute_channel(cfg_n, b, tmp_path)
    assert np.allclose(10 * np.log10(a.gain), 10 * np.log10(b.gain), atol=1e-3)


@pytest.mark.ns3
def test_ns3_lte_sinr_matches_formula(tmp_path):
    from qcellopt.ns3.validate import run_lte
    cfg = load_config(None, ["channel.model=ns3_run", "channel.fallback=null"])
    _ns3_or_skip(cfg)
    net = build_network(cfg)
    compute_channel(cfg, net, tmp_path)
    pr = build_problem(cfg, net)
    out = run_lte(cfg, net, pr, {"max_power": [pr.n_levels - 1] * pr.n_sectors}, tmp_path)
    v = out["methods"]["max_power"]
    assert v["n_ue_no_report"] == 0 and v["phy_check_max_abs_db"] < 1e-3
