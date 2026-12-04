import subprocess

import numpy as np

from ..utils import NotConfigured
from . import analytic, ns3  # noqa: F401  (ลงทะเบียนโมเดล)
from .base import CHANNEL_MODELS, PATHLOSS_MODELS


def compute_channel(cfg, net, run_dir):
    """เติม net.gain (U×n) และ net.serving (U,)

    ถ้าโมเดลหลักใช้ไม่ได้ (เช่น ไม่มี ns-3 ในเครื่อง) และตั้ง channel.fallback ไว้ จะใช้โมเดลสำรองแทน
    และบันทึกเหตุผลไว้ใน net.meta["channel_fallback"]"""
    ch = cfg["channel"]
    model = ch["model"]
    try:
        G = CHANNEL_MODELS.get_or_raise(model)(net, ch, cfg, run_dir)
    except (NotConfigured, RuntimeError, OSError, subprocess.TimeoutExpired) as e:
        fb = ch.get("fallback")
        if not fb or fb == model:
            raise
        net.meta["channel_fallback"] = f"{model} ใช้ไม่ได้ ({str(e).splitlines()[0]}) -> ใช้ {fb} แทน"
        model = fb
        G = CHANNEL_MODELS.get_or_raise(fb)(net, ch, cfg, run_dir)
    net.meta["channel_model"] = model
    net.gain = np.asarray(G, float)
    strongest = net.gain.argmax(1)
    if (cfg["network"].get("test_points") or {}).get("serving", "owner") == "strongest":
        net.serving = strongest
    else:
        net.serving = np.where(net.tp_owner >= 0, net.tp_owner, strongest)
    return net


def noise_w(ch):
    """สัญญาณรบกวนเชิงความร้อน: -174 dBm/Hz + 10log10(BW) + NF"""
    nz = ch.get("noise") or {}
    dbm = -174 + 10 * np.log10(float(nz.get("bandwidth_hz", 10e6))) + float(nz.get("noise_figure_db", 9.0))
    return 10 ** ((dbm - 30) / 10)
