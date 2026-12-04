"""สร้าง docs/cellsite_qopt_code_guide.pdf จาก cellsite_qopt_code_guide.html ด้วย Edge/Chrome แบบ headless

    python docs/code_guide/build_pdf.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "cellsite_qopt_code_guide.html"
OUT = HERE.parent / "cellsite_qopt_code_guide.pdf"

CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chromium-browser",
]


def find_browser():
    for c in CANDIDATES:
        p = c if os.path.isabs(c) else shutil.which(c)
        if p and Path(p).exists():
            return p
    sys.exit("ไม่พบ Edge/Chrome สำหรับแปลง HTML เป็น PDF")


if __name__ == "__main__":
    browser = find_browser()
    cmd = [browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
           f"--print-to-pdf={OUT}", SRC.as_uri()]
    subprocess.run(cmd, check=True, capture_output=True, timeout=180)
    print(f"[saved] {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
