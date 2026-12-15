#!/bin/bash
# ขั้น 1 หลายโจทย์พร้อมกันด้วย SLURM array: หนึ่งบรรทัดใน LIST = หนึ่งงาน
#   LIST (ไฟล์ข้อความ) แต่ละบรรทัด:  <config.yaml> [--set ... --set ...]
#     configs/default.yaml --set problem.sinr_target_db=3
#     configs/default.yaml --set problem.sinr_target_db=6
#     configs/examples/vienna_lte.yaml
#   sbatch --array=1-3 --export=ALL,LIST=split/hpc/jobs.txt split/hpc/stage1_array.slurm
# หมายเหตุ: build ns-3 ให้เสร็จก่อน (รัน stage1.slurm หนึ่งครั้ง) เพื่อไม่ให้หลายงาน build พร้อมกัน
#SBATCH --job-name=cellsite-stage1-arr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
##SBATCH --partition=compute

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONUNBUFFERED=1
: "${LIST:?ใส่ LIST=<ไฟล์รายการ> ผ่าน --export}"

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")
read -r CFG REST <<< "$LINE"
NS3_ROOT=${NS3_ROOT:-auto}
OUT=results/split/$(basename "${CFG%.*}")_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}

# auto_install=false: ใช้ ns-3 ที่ build ไว้แล้ว ไม่ build ซ้ำพร้อมกันหลายงาน
python split/stage1_hpc.py -c "$CFG" -c split/configs/hpc.yaml \
    --set channel.ns3.ns3_root="$NS3_ROOT" --set channel.ns3.auto_install=false -o "$OUT" $REST
