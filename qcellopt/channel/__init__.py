import subprocess
from pathlib import Path

import numpy as np

from ..ns3 import ns3_noise
from ..utils import NotConfigured
from . import analytic, ns3  # noqa: F401  (ลงทะเบียนโมเดล)
from .base import CHANNEL_MODELS, PATHLOSS_MODELS


def compute_channel(cfg, net, run_dir):
    """เติม net.gain (U×n) และ net.serving (U,)

    ถ้าโมเดลหลักใช้ไม่ได้ (เช่น ไม่มี ns-3 ในเครื่อง) และตั้ง channel.fallback ไว้ จะใช้โมเดลสำรองแทน
    และบันทึกเหตุผลไว้ใน net.meta["channel_fallback"]

    เรียกจาก pipeline.run_experiment (ขั้น 2)
      cfg     : dict config ทั้งหมด (ใช้ cfg["channel"], cfg["network"]["test_points"]["serving"])
      net     : Network จาก build_network(cfg) — ฟังก์ชันนี้แก้ net โดยตรง (เติม gain, serving, meta)
      run_dir : Path โฟลเดอร์ผล (pipeline.make_run_dir) ส่งต่อให้โมเดลที่ต้องเขียนไฟล์ เช่น ns3_run

    ตัวแปรภายใน
      ch       : cfg["channel"]
      model    : ชื่อโมเดล เช่น "3gpp_analytic", "ns3_run", "ns3_file" (ฟังก์ชันที่ลงทะเบียนใน CHANNEL_MODELS)
      fb       : ชื่อโมเดลสำรอง cfg["channel"]["fallback"]
      G        : gain เชิงเส้น (U, n)
      strongest: (U,) sector ที่ gain สูงสุดของแต่ละจุด
      net.serving: "strongest" = เลือก sector แรงสุด, "owner" (ค่าตั้งต้น) = ใช้ net.tp_owner ถ้ามี
    """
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
    _choose_noise(cfg, net, run_dir)
    strongest = net.gain.argmax(1)
    if (cfg["network"].get("test_points") or {}).get("serving", "owner") == "strongest":
        net.serving = strongest
    else:
        net.serving = np.where(net.tp_owner >= 0, net.tp_owner, strongest)
    return net


def _choose_noise(cfg, net, run_dir):
    """เลือกที่มาของ noise N ในเงื่อนไข SINR -> net.meta["noise_w"], net.meta["noise_source"]

      channel.noise.source
        auto   : ใช้ noise จาก ns-3 ถ้า channel model ส่งมาด้วย (ns3_run เขียน noise.csv พร้อม gain) ไม่เช่นนั้นสูตร Python
        ns3    : ต้องใช้ noise จาก ns-3 — ถ้า model ไม่ได้ส่งมา จะรัน ns-3 --mode=noise เอง
                 ถ้ารัน ns-3 ไม่ได้และตั้ง channel.fallback ไว้ จะใช้สูตร Python และบันทึกเหตุผลไว้ใน net.meta["noise_fallback"]
        python : สูตร noise_w() ด้านล่าง (-174 + 10log10(bandwidth_hz) + NF)
    """
    ch = cfg["channel"]
    src = str((ch.get("noise") or {}).get("source", "auto") or "auto")
    if src not in ("auto", "ns3", "python"):
        raise ValueError(f"channel.noise.source = {src} ไม่รู้จัก (auto | ns3 | python)")
    nz = net.meta.get("ns3_noise")
    if src == "ns3" and nz is None:
        try:
            nz = ns3_noise(cfg, Path(run_dir) / "ns3" / "noise")
            net.meta["ns3_noise"] = nz
        except (NotConfigured, RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            if not ch.get("fallback"):
                raise
            net.meta["noise_fallback"] = f"noise จาก ns-3 ใช้ไม่ได้ ({str(e).splitlines()[0]}) -> ใช้สูตร Python"
    if src != "python" and nz is not None:
        net.meta.update(noise_w=float(nz["noise_w"]), noise_source="ns3")
    else:
        net.meta.update(noise_w=noise_w(ch), noise_source="python")


def noise_w(ch):
    """สัญญาณรบกวนเชิงความร้อน: -174 dBm/Hz + 10log10(BW) + NF  คืนค่าเป็น W

      ch : cfg["channel"] (ใช้ ch["noise"]["bandwidth_hz"], ch["noise"]["noise_figure_db"])
    """
    nz = ch.get("noise") or {}
    dbm = -174 + 10 * np.log10(float(nz.get("bandwidth_hz", 10e6))) + float(nz.get("noise_figure_db", 9.0))
    return 10 ** ((dbm - 30) / 10)
