"""channel gain จากสูตร 3GPP (ใช้แทน ns-3 ชั่วคราว และใช้ตรวจเทียบกับผล ns-3)

gain_dB[u, j] = G_ant(มุมจาก sector j ไปจุด u) - PL(ระยะ) + shadowing(site ของ j)
"""
import numpy as np

from .base import CHANNEL_MODELS, PATHLOSS_MODELS


# ---------------- path loss (d ในหน่วย m, fc ในหน่วย GHz) ----------------
@PATHLOSS_MODELS.register("tr36942_macro")
def pl_36942(d2d, d3d, fc, h_bs, h_ut, ch):
    """3GPP TR 36.942 macro urban: 40(1-4e-3 Δh)log10(R km) - 18log10(Δh) + 21log10(f MHz) + 80
    Δh = ความสูงเสาเหนือหลังคา (15 m ให้สูตรคุ้นเคย 128.1 + 37.6 log10 R ที่ 2 GHz)"""
    dh = float(ch.get("bs_above_rooftop_m", 15.0))
    return (40 * (1 - 4e-3 * dh) * np.log10(d2d / 1000) - 18 * np.log10(dh)
            + 21 * np.log10(fc * 1000) + 80)


@PATHLOSS_MODELS.register("tr38901_uma")
def pl_38901_uma(d2d, d3d, fc, h_bs, h_ut, ch):
    """3GPP TR 38.901 UMa (รูปย่อ ไม่คิด breakpoint) los: PL1, nlos: max(PL_LOS, PL'_NLOS)"""
    los = 28.0 + 22 * np.log10(d3d) + 20 * np.log10(fc)
    if ch.get("los", "nlos") == "los":
        return los
    return np.maximum(los, 13.54 + 39.08 * np.log10(d3d) + 20 * np.log10(fc) - 0.6 * (h_ut - 1.5))


@PATHLOSS_MODELS.register("tr38901_umi")
def pl_38901_umi(d2d, d3d, fc, h_bs, h_ut, ch):
    los = 32.4 + 21 * np.log10(d3d) + 20 * np.log10(fc)
    if ch.get("los", "nlos") == "los":
        return los
    return np.maximum(los, 22.4 + 35.3 * np.log10(d3d) + 21.3 * np.log10(fc) - 0.3 * (h_ut - 1.5))


@PATHLOSS_MODELS.register("free_space")
def pl_free_space(d2d, d3d, fc, h_bs, h_ut, ch):
    return 20 * np.log10(d3d) + 20 * np.log10(fc * 1e9) - 147.55


# ---------------- รูปแบบสายอากาศ sector (3GPP TR 36.942 / 38.901) ----------------
def antenna_gain_db(phi_deg, theta_deg, tilt_deg, ant):
    """phi: มุมแนวนอนเทียบ boresight, theta: มุมก้มจากแนวราบ (+ = ต่ำกว่าแนวราบ)"""
    phi = (phi_deg + 180) % 360 - 180
    am = ant.get("am_db", 20.0)
    a_h = -np.minimum(12 * (phi / ant.get("phi3db_deg", 65.0)) ** 2, am)
    if ant.get("use_vertical", False):
        a_v = -np.minimum(12 * ((theta_deg - tilt_deg) / ant.get("theta3db_deg", 10.0)) ** 2,
                          ant.get("sla_v_db", 20.0))
        a = -np.minimum(-(a_h + a_v), am)
    else:
        a = a_h
    return ant.get("max_gain_dbi", 15.0) + a


@CHANNEL_MODELS.register("3gpp_analytic")
def analytic_gain(net, ch, cfg, run_dir):
    """gain จากสูตร 3GPP: G_ant - PL + shadowing  คืน gain เชิงเส้น (U, n)

    เรียกผ่าน compute_channel เมื่อ cfg["channel"]["model"] = "3gpp_analytic"
      net     : Network (ใช้ test_points, sectors, tp_height_m)
      ch      : cfg["channel"] (pathloss, frequency_ghz, antenna, shadowing_db, min_distance_m, los)
      cfg     : config ทั้งหมด (ใช้ cfg["experiment"]["seed"] สุ่ม shadowing)
      run_dir : ไม่ได้ใช้ (รับไว้ให้รูปแบบเหมือนโมเดลอื่น)

    ตัวแปรภายใน (shape (U, n) = จุดทดสอบ × sector)
      pts : (U, 2) พิกัดจุดทดสอบ (m)    sx : (n, 2) พิกัด sector
      h_bs, az, tilt : (n,) ความสูงเสา, ทิศ (azimuth), มุมก้มของแต่ละ sector    h_ut : ความสูงผู้ใช้
      dx, dy  : ระยะแกน x/y จาก sector ไปจุด    d2d : ระยะแนวราบ (ไม่ต่ำกว่า min_distance_m)    d3d : ระยะ 3 มิติ
      bearing : ทิศจาก sector ไปจุด (0° = เหนือ)  theta : มุมก้มจากเสาลงหาจุด
      g_ant   : antenna gain (dBi)   pl : path loss (dB)   shadow : shadowing (dB) เท่ากันทุก sector ใน site เดียวกัน
    """
    pts = net.test_points
    sx = net.sector_xy()
    h_bs = np.array([s.height_m for s in net.sectors])
    az = np.array([s.azimuth_deg for s in net.sectors])
    tilt = np.array([s.tilt_deg for s in net.sectors])
    h_ut = net.tp_height_m

    dx = pts[:, None, 0] - sx[None, :, 0]
    dy = pts[:, None, 1] - sx[None, :, 1]
    d2d = np.maximum(np.hypot(dx, dy), ch.get("min_distance_m", 35.0))
    d3d = np.sqrt(d2d ** 2 + (h_bs - h_ut) ** 2)
    bearing = np.degrees(np.arctan2(dx, dy))                  # 0° = เหนือ ตามเข็มนาฬิกา
    theta = np.degrees(np.arctan2(h_bs - h_ut, d2d))

    g_ant = antenna_gain_db(bearing - az, theta, tilt, ch.get("antenna") or {})
    pl = PATHLOSS_MODELS.get_or_raise(ch.get("pathloss", "tr36942_macro"))(
        d2d, d3d, float(ch.get("frequency_ghz", 2.0)), h_bs, h_ut, ch)

    shadow = 0.0
    sigma = float(ch.get("shadowing_db", 0.0))
    if sigma > 0:   # shadowing เดียวกันสำหรับทุก sector ของ site เดียวกัน
        rng = np.random.default_rng(cfg["experiment"]["seed"] + 2)
        site_ids = net.site_ids
        col = np.array([site_ids.index(s.site_id) for s in net.sectors])
        shadow = rng.normal(0, sigma, (len(pts), len(site_ids)))[:, col]
    return 10 ** ((g_ant - pl + shadow) / 10)
