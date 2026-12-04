"""channel gain จาก ns-3

ns3_run  : ส่งออก sites.csv / ues.csv -> รัน ns-3 (ns3/cellsite-ns3, --mode=gain) -> อ่าน gain.csv กลับมา
           ใช้ ThreeGpp{Uma,UmiStreetCanyon,Rma}PropagationLossModel + channel condition (LOS/NLOS) + shadowing ของ ns-3
ns3_file : อ่านไฟล์ gain ที่ได้จาก ns-3 แล้ว (รันเองภายนอก เช่น scenario LENA / 5G-LENA ที่เขียนแยก)

รูปแบบไฟล์ gain (long format):  ue_id, sector_id, gain_db [, los]
    gain_db = antenna gain - path loss [+ shadowing] ของ sector_id ไปยัง ue_id (ไม่รวมกำลังส่ง)
    ue_id / sector_id ต้องตรงกับลำดับในไฟล์ที่ส่งออก (0..U-1, 0..n-1)
"""
from pathlib import Path

from ..config import resolve_path
from ..ns3 import load_gain_csv, ns3_gain
from ..utils import NotConfigured
from .base import CHANNEL_MODELS


@CHANNEL_MODELS.register("ns3_file")
def ns3_file(net, ch, cfg, run_dir):
    path = (ch.get("ns3") or {}).get("gain_file")
    if not path:
        raise NotConfigured("TODO: ตั้ง channel.ns3.gain_file = path ของไฟล์ gain.csv ที่ได้จาก ns-3")
    return load_gain_csv(resolve_path(path), net)


@CHANNEL_MODELS.register("ns3_run")
def ns3_run(net, ch, cfg, run_dir):
    G, los = ns3_gain(cfg, net, Path(run_dir) / "ns3" / "gain")
    net.meta["ns3_los_fraction"] = float((los == 1).mean())
    return G
