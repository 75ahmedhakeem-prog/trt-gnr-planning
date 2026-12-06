"""Thermal dose CEM43T90 of the reference cases (Table 4) and the ANN designs (Table 7) from the full delta-P1 + Pennes temperature histories.

CEM43 of each voxel is summed over the 60 min session, Eq. (16) of the manuscript (Sapareto and Dewey 1984):
    CEM43 = sum_i R^(43 - T_i) dt,  R = 0.25 for T_i < 43 C, R = 0.5 for T_i >= 43 C,
with T_i sampled every dt = 30 s. CEM43T90 is the value exceeded in 90% of the tumour volume; five identical
weekly sessions are summed. The script also reports T90 and T50 (session-mean temperatures) as a check against
Tables 4 and 7, and the laser power P = I pi S^2 / 4, Eq. (17).
Run inside src/:  python cem_t90.py   ->  ../data/cem_t90.json
"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coupled as C

EVERY = 30.0          # s, sampling interval of the temperature history
N_HT = 5              # heating sessions
REF = dict(depth=2.5, Dt=9.0, gnr=0.15, perf=1e-3)      # reference tumour (Table 4)
UNSEEN = dict(depth=2.5, Dt=9.0, gnr=0.15, perf=1.5e-3)  # unseen tumour of the ANN designs (Table 7)


def cem43(Th, every=EVERY):
    """CEM43 (min) of every voxel for one session; Th has shape (n_times, TR, TZ) in degC"""
    R = np.where(Th >= 43.0, 0.5, 0.25)
    return (R ** (43.0 - Th)).sum(0) * every / 60.0


def summary(Th, tum, I, S):
    Vt = C.VC[tum]; Tm = Th.mean(0); cem = cem43(Th)
    c90 = C.pct(cem[tum], Vt, 0.10)            # exceeded in 90% of the tumour volume
    return dict(I_W_cm2=float(I), S_mm=float(S), P_W=float(I * np.pi * (S / 10.0) ** 2 / 4.0),
                T90=C.pct(Tm[tum], Vt, 0.10), T50=C.pct(Tm[tum], Vt, 0.50),
                CEM43T90_session_min=c90, CEM43T90_total_min=N_HT * c90)


def history(lam, I, S, h, p):
    Th, tum, skin = C.session(lam, I, S, p["depth"], p["Dt"], p["gnr"], p["perf"], h, every=EVERY)
    return Th[1:], tum                                 # drop the t = 0 frame


res = {}
for name, lam, S, h in [("808 nm, MPE, S25, h200", 808, 25, 200.0), ("808 nm, MPE, S25, h1000", 808, 25, 1000.0),
                        ("808 nm, MPE, S20, h200", 808, 20, 200.0)]:
    Th, tum = history(lam, C.MPE[lam], S, h, REF); res[name] = summary(Th, tum, C.MPE[lam], S)

# 1064 nm scaled to the T50 of the 808 nm reference case, as in step1.py
Th0, tum = history(808, C.MPE[808], 25, 200.0, REF)
target = C.pct(Th0.mean(0)[tum], C.VC[tum], 0.5)
Th1, tum = history(1064, 1.0, 25, 200.0, REF)
I1 = (target - 37.0) / (C.pct(Th1.mean(0)[tum], C.VC[tum], 0.5) - 37.0)
res["1064 nm, matched T50, S25, h200"] = summary(37.0 + I1 * (Th1 - 37.0), tum, I1, 25)

# ANN designs verified with delta-P1 (design_trt.py)
D = json.load(open("../data/design_trt.json"))
for key, row in D.items():
    lam, S, h = int(row["lam_nm"]), row["spot_mm"], row["h_cool"]; I = row["f_mpe"] * C.MPE[lam]
    Th, tum = history(lam, I, S, h, UNSEEN); res["ANN " + key] = summary(Th, tum, I, S)

for k, v in res.items():
    print(f"{k:34s} P = {v['P_W']:.2f} W  T90/T50 = {v['T90']:.2f}/{v['T50']:.2f} C  "
          f"CEM43T90 = {v['CEM43T90_session_min']:.2f} min/session, {v['CEM43T90_total_min']:.1f} min total")
json.dump(res, open("../data/cem_t90.json", "w"), indent=1, default=float)
