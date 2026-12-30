"""Validation of the coupled model against published measurements (Sections 2.12, 3.12; Table 11, Fig. 11).

Two independent published animal experiments are reproduced. No parameter is fitted to either of them:
perfusion (1e-3 1/s) and the surface heat-transfer coefficient (10 W/m2/K) keep the values of the human
model of design_sim.py, and the nanoshell load is taken in the saturated regime, where the result no
longer depends on it.

  A. Diagaradjane et al., Nano Lett 2008;8:1492-500, doi:10.1021/nl080496z
     Gold nanoshells i.v.; subcutaneous HCT116 tumours of 7-8 mm in nude mice; 808 nm, 350 mW/cm2
     average irradiance over a 10 mm spot, 20 min; baseline 30 +- 1 C. Measured (their text):
       no nanoshells          core dT 2.5-3.5 C
       0.6 W setting          core dT 10 +- 1.5 C, base dT 8 +- 0.5 C
       0.4 / 0.8 W settings   core dT 4-5 C / 13-15 C
       MR thermometry         whole tumour dT ~11.0 C, periphery ~15.0 C
       10 Gy single fraction 3-5 min after heating; tumour-volume doubling times 4, 9, 17 and 29 days
       for the untreated, heated, irradiated and combined groups.

  B. Bianchi et al., Int J Hyperthermia 2021;38:1099-110, doi:10.1080/02656736.2021.1956601
     4T1 tumours of 76.1 mm3 in nude mice; 2.6 W over an 8 mm spot, 90 s; infrared thermography.
     Their Table 2 gives dT for the saline arms: 22 C at 808 nm and 26 C at 1064 nm. Only the saline
     arms are used: the nanorods were injected as a bolus and their distribution was not measured.

Run inside src/:  python validate_published.py   ->  ../data/validation_published.json
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import coupled as C
from val_geom import Geom, pct

PERF, HTOP = 1e-3, 10.0        # as in the human model; not fitted to any measurement here
MUA_SAT = 1.5                  # mm^-1; above ~0.8 the predicted rises change by less than 5%
GM = Geom(R=12.5, H=12.5, NR=100, NZ=100, TR=50, TZ=50, skin=0.5)


def mouse(lam, I, spot, Dt, mua_gnr, t, T0=30.0, depth=0.0):
    """temperature rise (K) at the tumour core, base, volume mean, hottest decile and surface"""
    Th, tum, skin, _ = GM.session(lam, I, spot, depth, Dt, mua_gnr, PERF, HTOP, t,
                                  every=max(5.0, t / 40), T0=T0)
    zc0 = GM.skin + depth + Dt / 2
    e = Th[-1] - T0
    return dict(core=float(e[0, int(np.abs(GM.zt - zc0).argmin())]),
                base=float(e[0, int(np.abs(GM.zt - (zc0 + Dt / 2 - 0.5)).argmin())]),
                mean=float((e[tum] * GM.VC[tum]).sum() / GM.VC[tum].sum()),
                p90=pct(e[tum], GM.VC[tum], 0.90),
                surf=float(e[:, 0].max()))


def ter_from_field(Th3, p, d=10.0, tint=4.0 / 60.0, every=30.0):
    """dose that alone gives the heated effect, divided by the delivered dose"""
    e_h, _ = C.fraction_eqd(Th3, p, d=d, tint=tint, every=every)
    a37 = p["a37"]; b37 = a37 / p["ab37"]
    E = np.asarray(e_h) * (a37 + b37 * 2.0)
    return (-a37 + np.sqrt(a37 ** 2 + 4 * b37 * E)) / (2 * b37) / d


def main():
    out = {}

    # ---- consistency: with human dimensions the animal geometry must reproduce Table 4 -----------
    gh = Geom(R=25.0, H=25.0, NR=100, NZ=100, TR=50, TZ=50, skin=1.5)
    Th, tum, _, _ = gh.session(808, C.MPE[808], 25, 2.5, 9.0, 0.15, 1e-3, 200.0, 3600.0, every=30.0)
    Tm = Th[1:].mean(0)
    out["human_check"] = dict(T90=pct(Tm[tum], gh.VC[tum], 0.10), T50=pct(Tm[tum], gh.VC[tum], 0.50))

    # ---- A. temperatures ------------------------------------------------------------------------
    Dt, spot, t = 7.5, 10.0, 1200.0
    ctrl = mouse(808, 0.350, spot, Dt, 0.0, t)
    nano = mouse(808, 0.350, spot, Dt, MUA_SAT, t)
    lo = mouse(808, 0.350 * 0.4 / 0.6, spot, Dt, MUA_SAT, t)
    hi = mouse(808, 0.350 * 0.8 / 0.6, spot, Dt, MUA_SAT, t)
    out["A"] = dict(
        control_core=("2.5-3.5", ctrl["core"]),
        nano_core=("10 +- 1.5", nano["core"]),
        nano_base=("8 +- 0.5", nano["base"]),
        whole_tumour=("11.0", nano["mean"]),
        periphery=("15.0", nano["p90"]),
        ratio_gold_nogold=("2.9-4.0", nano["core"] / ctrl["core"]),
        ratio_periphery_whole=("1.36", nano["p90"] / nano["mean"]),
        ratio_08_06=("1.3-1.5", hi["core"] / nano["core"]),
        ratio_04_06=("0.40-0.50", lo["core"] / nano["core"]),
        saturation={m: mouse(808, 0.350, spot, Dt, m, t)["mean"] for m in (0.8, 1.5, 3.0)})

    # ---- B. wavelength dependence of tissue heating, saline arms --------------------------------
    Dt_B = (6 * 76.1 / np.pi) ** (1 / 3)
    I_B = 2.6 / (np.pi * 0.4 ** 2)
    out["B"] = {str(lam): (meas, mouse(lam, I_B, 8.0, Dt_B, 0.0, 90.0)["surf"])
                for lam, meas in ((808, 22.0), (1064, 26.0))}

    # ---- A. end to end: measured temperature field in, radiation enhancement out -----------------
    Th_f, tum_f, _, _ = GM.session(808, 0.350, spot, 0.0, Dt, MUA_SAT, PERF, HTOP, t, every=30.0, T0=30.0)
    dT = Th_f - 30.0
    scale = 11.0 / ((dT[-1][tum_f] * GM.VC[tum_f]).sum() / GM.VC[tum_f].sum())   # match the measured mean
    Th_s = 30.0 + scale * dT
    ter = {}
    for name, p in (("SiHa", C.TUM), ("ab10", dict(C.TUM, ab37=10.0))):
        tf = ter_from_field(Th_s, p)
        ter[name] = float((tf[tum_f] * GM.VC[tum_f]).sum() / GM.VC[tum_f].sum())
    dbl = dict(control=4.0, heat=9.0, radiation=17.0, combined=29.0)
    sgd = {k: v - dbl["control"] for k, v in dbl.items() if k != "control"}
    out["end_to_end"] = dict(model=ter, scale=float(scale), doubling_times=dbl,
                             measured=(sgd["combined"] - sgd["heat"]) / sgd["radiation"])

    json.dump(out, open("../data/validation_published.json", "w"), indent=1, default=float)
    print(f"human check  T90 {out['human_check']['T90']:.3f}  T50 {out['human_check']['T50']:.3f}")
    for k, v in out["A"].items():
        if k != "saturation":
            print(f"A {k:<24} measured {v[0]:>10}  model {v[1]:.2f}")
    for k, v in out["B"].items():
        print(f"B {k+' nm, no gold':<24} measured {v[0]:>10.0f}  model {v[1]:.1f}")
    print(f"end to end: model TER {ter['SiHa']:.2f} (SiHa), {ter['ab10']:.2f} (a/b=10); "
          f"measured {out['end_to_end']['measured']:.2f}")


if __name__ == "__main__":
    main()
