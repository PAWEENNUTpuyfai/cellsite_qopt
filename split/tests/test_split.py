"""ทดสอบการรันแบบแยกขั้น (ไม่ต้องมี ns-3 / IBM): ขั้น 1 -> ขั้น 2 (numpy แทน IBM) -> ขั้น 3

    python -m pytest split/tests -q
"""
import sys
from pathlib import Path

SPLIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SPLIT))

from common import load_bundle, load_cfg, read_json  # noqa: E402
from stage1_hpc import run_stage1  # noqa: E402
from stage2_ibm import run_stage2  # noqa: E402
from stage3_merge import merge  # noqa: E402

NO_NS3 = ["channel.model=3gpp_analytic", "channel.noise.source=python", "channel.fallback=null",
          "validation.ns3_lte.enabled=false", "validation.ns3_gain_compare.enabled=false",
          "quantum.ansatz.reps=[1]", "quantum.train.restarts=1", "quantum.train.maxiter=30",
          "quantum.sample.backend=numpy", "quantum.resources.target=none", "quantum.resources.export_qasm=false",
          "classical.methods=[brute_force,max_power,sa_qubo]", "experiment.save_plots=false"]


def test_split_roundtrip(tmp_path):
    cfg = load_cfg([], NO_NS3)
    res1, _ = run_stage1(cfg, tmp_path, quantum="sim", validate=False)
    b = load_bundle(tmp_path / "stage1_hpc" / "bundle.pkl")
    assert "p1" in b["quantum_params"] and b["res"]["reference"]["cost"] is not None

    res2 = run_stage2(tmp_path, [], ["quantum.sample.backend=numpy", "quantum.resources.target=none",
                                     "quantum.resources.export_qasm=false"])
    assert res2["quantum"]["p1"]["train_backend"].startswith("stage1")      # ใช้ γ, β จากขั้น 1 ไม่ train ซ้ำ
    assert list(res2["quantum"]["p1"]["params"]) == list(res1["quantum"]["p1"]["params"])

    merge(tmp_path)
    final = read_json(tmp_path / "final" / "results.json")
    assert {"sim_p1", "p1"} <= set(final["quantum"])
    assert (tmp_path / "final" / "summary.csv").is_file()


def test_stage0_then_stage1(tmp_path):
    from common import apply_stage1_overrides
    from stage0_ns3 import run_stage0
    cfg = load_cfg([], NO_NS3)
    net0 = run_stage0(cfg, tmp_path)
    s0 = load_bundle(tmp_path / "stage0_ns3" / "ns3_bundle.pkl")
    cfg1 = apply_stage1_overrides(s0["cfg"], [str(SPLIT / "configs" / "hpc.yaml")],
                                  ["quantum.train.maxiter=10", "experiment.name=t0"])
    res1, b = run_stage1(cfg1, tmp_path, quantum="off", validate=False, stage0=s0)
    assert (b["net"].gain == net0.gain).all() and res1["reference"]["cost"] is not None
    import pytest
    for bad in ("channel.model=ns3_run", "network.random.n_sites=3", "experiment.seed=1"):
        with pytest.raises(SystemExit):
            apply_stage1_overrides(s0["cfg"], [], [bad])


def test_stage2_rejects_problem_changes(tmp_path):
    import pytest
    from common import apply_stage2_overrides
    cfg = load_cfg([], NO_NS3)
    with pytest.raises(SystemExit):
        apply_stage2_overrides(cfg, [], ["problem.sinr_target_db=3"])
    assert apply_stage2_overrides(cfg, [], ["quantum.sample.shots=10"])["quantum"]["sample"]["shots"] == 10
