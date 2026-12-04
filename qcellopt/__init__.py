"""qcellopt: กรอบงานวิจัย optimization กำลังส่งของ cell site ด้วยวิธีดั้งเดิม (classical) และควอนตัม

ลำดับขั้น (ดู qcellopt.experiments.pipeline):
    network (เสา/sector) -> channel (3GPP analytic หรือ ns-3) -> problem (SINR + พลังงาน)
    -> classical baselines -> encoding -> QUBO/Ising -> ansatz (QAOA/HEA) -> backend (numpy/Aer/IBM)
"""
__version__ = "0.1.0"
