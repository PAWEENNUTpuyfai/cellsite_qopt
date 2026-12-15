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


@pytest.mark.parametrize("name", ["one_hot", "unary", "domain_wall", "binary"])
@pytest.mark.parametrize("L", [2, 3, 4, 5])
def test_encode_decode_roundtrip(name, L):
    enc = ENCODINGS[name](3, L)
    for ch in itertools.product(range(L), repeat=3):
        assert list(enc.decode(enc.encode(ch))) == list(ch)


@pytest.mark.parametrize("name", ["one_hot", "unary", "domain_wall", "binary"])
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


@pytest.mark.parametrize("name", ["one_hot", "unary", "domain_wall"])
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
    assert net.meta["noise_source"] == "python"


def test_noise_source_python_and_ns3_fallback(tmp_path):
    _, pr = small_problem("channel.noise.source=python")
    assert pr.meta["noise_source"] == "python"
    assert np.isclose(10 * np.log10(pr.noise_w * 1000), -174 + 70 + 9.0)
    cfg = load_config(None, ["channel.model=3gpp_analytic", "channel.noise.source=ns3", "channel.fallback=3gpp_analytic",
                             "channel.ns3.launcher=native", "channel.ns3.ns3_root=" + str(tmp_path / "no-ns3")])
    net = build_network(cfg)
    compute_channel(cfg, net, tmp_path)
    assert net.meta["noise_source"] == "python" and "noise_fallback" in net.meta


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
    # noise มาจาก ns-3 (50 RB × 180 kHz) -> SINR ที่ optimizer ทำนายตรงกับที่ ns-3 LTE วัดได้
    assert pr.meta["noise_source"] == "ns3"
    assert np.isclose(10 * np.log10(pr.noise_w * 1000), -174 + 10 * np.log10(9e6) + 9.0, atol=1e-6)
    assert abs(v["error_db_mean"]) < 1e-3 and v["error_db_max_abs"] < 1e-3


def _latlon_files(tmp_path):
    """เสา 2 site (lat/lon) + ไฟล์ข้อมูลวัดที่อ้างถึงเสาด้วย enb_id / sector_id"""
    import pandas as pd
    sites = pd.DataFrame(dict(enb_id=[10, 10, 20], sector_id=[1, 2, 1], latitude=[48.200, 48.200, 48.205],
                              longitude=[16.360, 16.360, 16.370], height_m=30, azimuth_deg=[0, 180, 90]))
    meas = pd.DataFrame(dict(enb_id=[10, 10, 20, 20, 99], sector_id=[1, 2, 1, 1, 1],
                             latitude=[48.201, 48.199, 48.205, 48.2052, 48.201],
                             longitude=[16.360, 16.360, 16.372, 16.3721, 16.361],
                             sinr_db=[5.0, 3.0, 10.0, -2.0, 0.0], pathloss_db=[100.0, 101, 102, 103, 104],
                             operator=["A", "A", "A", "A", "A"]))
    sites.to_csv(tmp_path / "sites.csv", index=False)
    meas.to_csv(tmp_path / "meas.csv", index=False)
    return [f"network.source=file", f"network.file.path={(tmp_path / 'sites.csv').as_posix()}",
            "network.file.coords=latlon", "network.file.columns={site_id: enb_id}",
            "network.test_points.mode=file", f"network.test_points.file={(tmp_path / 'meas.csv').as_posix()}",
            "network.test_points.coords=latlon", "network.test_points.filters={operator: A}"]


def test_measured_points_share_site_frame_and_serving(tmp_path):
    from qcellopt.network.sites import latlon_to_xy
    cfg = load_config(None, _latlon_files(tmp_path) + ["network.test_points.per_sector=null"])
    net = build_network(cfg)
    ref = net.meta["ref_latlon"]
    # จุดวัด 0 อยู่เหนือเสา 10 ไป 0.001° ≈ 111 m ในกรอบเดียวกับเสา
    sx, sy = latlon_to_xy(48.200, 16.360, ref)
    assert np.allclose(net.test_points[0], [sx, sy + 111.2], atol=1.0)
    # จับคู่ (enb_id, sector_id) -> ลำดับ sector; จุดของ enb 99 (ไม่อยู่ในโจทย์) ถูกตัด
    assert [net.sectors[j].name for j in net.tp_owner] == ["10-1", "10-2", "20-1", "20-1"]
    assert list(net.tp_info.sinr_db) == [5.0, 3.0, 10.0, -2.0]


def test_measured_points_pick_worst_per_sector(tmp_path):
    cfg = load_config(None, _latlon_files(tmp_path) + ["network.test_points.per_sector=1",
                                                       "network.test_points.pick=worst"])
    net = build_network(cfg)
    assert len(net.tp_owner) == 3 and sorted(net.tp_info.sinr_db) == [-2.0, 3.0, 5.0]


def test_run_writes_report(tmp_path):
    """ทุกการรันต้องมี report.md + report.xlsx ที่มีสถานี ผู้ใช้ gain และผลของทุกวิธี"""
    import pandas as pd
    from qcellopt.experiments.pipeline import run_experiment
    cfg = load_config(None, ["channel.model=3gpp_analytic", "channel.fallback=null", "quantum.enabled=false",
                             "validation.ns3_lte.enabled=false", "validation.ns3_gain_compare.enabled=false",
                             "experiment.save_plots=false"])
    res = run_experiment(cfg, tmp_path, verbose=False)
    assert "report" not in res["skipped"]
    assert (tmp_path / "report.md").exists()
    xl = pd.read_excel(tmp_path / "report.xlsx", sheet_name=None)
    assert {"1_inputs", "2_sites", "3_users", "4_gain_db", "6_methods", "7_sinr_per_user"} <= set(xl)
    assert len(xl["2_sites"]) == 4 and len(xl["3_users"]) == 4
    m = xl["6_methods"].set_index("method")
    assert m.loc["brute_force", "cost"] == pytest.approx(res["reference"]["cost"])


def test_ibm_backend_local_mode(tmp_path, monkeypatch):
    """เส้นทางส่งงาน IBM ทั้งหมด (transpile -> SamplerV2 -> counts -> job cache) ด้วย fake backend แบบ local
    ไม่ต้องมีบัญชี/เน็ต — fake backend ทำหน้าที่แทนเครื่องจริง"""
    pytest.importorskip("qiskit_aer")
    fp = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    from qcellopt.quantum import backends as B

    fake = fp.FakeGuadalupeV2()     # 16 คิวบิต

    class FakeService:
        def __init__(self):
            self.submitted = {}

        def job(self, job_id):
            return self.submitted[job_id]

    svc = FakeService()
    monkeypatch.setattr(B, "connect_ibm", lambda bc: svc)
    monkeypatch.setattr(B, "pick_ibm_backend", lambda s, name, n: fake)

    cfg, pr = small_problem("network.random.n_sites=1")
    qubo, enc, _ = build_qubo(pr, {"name": "one_hot"})
    ansatz = make_ansatz("qaoa", qubo, enc, 1, {"qaoa": {"mixer": "x"}})
    theta = ansatz.initial_params(np.random.default_rng(0))
    bc = dict(dry_run=False, job_cache=str(tmp_path / "jobs.json"), dynamical_decoupling=False,
              optimization_level=1)

    be = B.IBMBackend(bc, qubo.n, seed=0)
    orig_run = be.sampler.run

    def run(*a, **k):
        job = orig_run(*a, **k)
        svc.submitted[job.job_id()] = job
        return job
    be.sampler.run = run
    idx, w = be.distribution(ansatz, theta, shots=256)
    assert w.sum() == 256 and idx.max() < 2 ** qubo.n
    assert be.jobs[-1]["status"] == "DONE" and not be.jobs[-1]["cached"]

    be2 = B.IBMBackend(bc, qubo.n, seed=0)     # รันซ้ำ: ต้องดึง job เดิมจาก cache ไม่ส่งใหม่
    be2.sampler.run = lambda *a, **k: pytest.fail("ไม่ควรส่งงานใหม่")
    be2.distribution(ansatz, theta, shots=256)
    assert be2.jobs[-1]["cached"] and be2.jobs[-1]["job_id"] == be.jobs[-1]["job_id"]

    be3 = B.IBMBackend({**bc, "dry_run": True}, qubo.n, seed=0)
    with pytest.raises(B.NotConfigured, match="dry_run"):
        be3.distribution(ansatz, theta, shots=256)
    with pytest.raises(B.NotConfigured, match="max_2q"):
        B.IBMBackend({**bc, "max_2q": 0}, qubo.n, seed=0).distribution(ansatz, theta, shots=256)


def test_load_dotenv(tmp_path, monkeypatch):
    from qcellopt.utils import load_dotenv
    monkeypatch.delenv("QCO_TEST_A", raising=False)
    (tmp_path / ".env").write_text('# c\nQCO_TEST_A="x=1"\nexport QCO_TEST_B=2\n', encoding="utf-8")
    monkeypatch.delenv("QCO_TEST_B", raising=False)
    assert set(load_dotenv(tmp_path / ".env")) == {"QCO_TEST_A", "QCO_TEST_B"}
    import os
    assert os.environ["QCO_TEST_A"] == "x=1" and os.environ["QCO_TEST_B"] == "2"


def test_sweep_shared_reuses_classical(tmp_path):
    from qcellopt.experiments import run_experiment
    ov = ["channel.model=3gpp_analytic", "quantum.enabled=false", "experiment.save_plots=false",
          "validation.ns3_lte.enabled=false", "validation.ns3_gain_compare.enabled=false"]
    shared = {}
    a = run_experiment(load_config(None, ov + ["encoding.name=one_hot"]), tmp_path / "a", verbose=False, shared=shared)
    b = run_experiment(load_config(None, ov + ["encoding.name=binary"]), tmp_path / "b", verbose=False, shared=shared)
    c = run_experiment(load_config(None, ov + ["encoding.name=binary", "experiment.seed=99"]), tmp_path / "c",
                       verbose=False, shared=shared)
    assert "reused_from" not in a and b["reused_from"] == str(tmp_path / "a") and "reused_from" not in c
    assert not any(k.startswith(("1.", "2.", "4.")) for k in b["timing_s"])
    assert b["reference"] == a["reference"] and b["qubo"]["n_qubits"] != a["qubo"]["n_qubits"]
