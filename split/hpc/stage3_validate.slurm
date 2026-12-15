#!/bin/bash
# ขั้น 3 บน HPC — ใช้เฉพาะเมื่อ HPC มี ns-3 (แบบ B)
# แบบ A (ns-3 อยู่บนเครื่อง Windows/WSL): รันบนเครื่องนั้นแทน  python split/stage3_merge.py <job dir> --validate
#   (คัดลอกโฟลเดอร์ stage2_ibm กลับมาไว้ใน <job dir> ก่อน)
#   sbatch --export=ALL,JOB=results/split/default_123456 split/hpc/stage3_validate.slurm
#SBATCH --job-name=cellsite-stage3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
##SBATCH --partition=compute

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
export PYTHONUNBUFFERED=1
: "${JOB:?ใส่ JOB=<โฟลเดอร์งาน> ผ่าน --export}"

python split/stage3_merge.py "$JOB" --validate
