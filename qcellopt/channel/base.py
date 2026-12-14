from ..utils import Registry

# ทะเบียนชื่อ -> ฟังก์ชัน: ฟังก์ชันที่ติด @CHANNEL_MODELS.register("ชื่อ") จะถูกเลือกด้วย cfg["channel"]["model"]
#   ทุกโมเดล channel มีรูปแบบ f(net, ch, cfg, run_dir) -> gain เชิงเส้น (U, n)  (ดู compute_channel)
CHANNEL_MODELS = Registry("channel.model")
# path loss model ถูกเลือกด้วย cfg["channel"]["pathloss"]  รูปแบบ f(d2d, d3d, fc, h_bs, h_ut, ch) -> PL (dB)
PATHLOSS_MODELS = Registry("channel.pathloss")
