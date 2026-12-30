"""Mouse-scale geometry for validating the coupled model against published photothermal measurements.

Same physics as src/design_sim.py (delta-P1 light transport via dp1.solve, finite-volume Pennes bioheat),
with the grid and tissue layout made parametric so that a murine subcutaneous tumour can be represented.
Optical and thermal properties are the manuscript's own values; nothing new is introduced.
"""
import os, sys
SRC = "/home/claude/repo/trt-gnr-planning/src"
sys.path.insert(0, SRC)
import numpy as np, dp1
from design_sim import MUA, SCAT, THERM, RHOC_B


class Geom:
    """Axisymmetric slab: skin 0..skin_mm, soft tissue below, sphere of diameter Dt whose top lies depth_mm
    below the skin surface. Light enters over a beam of diameter spot_mm."""

    def __init__(self, R=12.5, H=12.5, NR=100, NZ=100, TR=50, TZ=50, skin=0.5):
        self.R, self.H, self.NR, self.NZ, self.TR, self.TZ, self.skin = R, H, NR, NZ, TR, TZ, skin
        self.DR, self.DZ = R / NR, H / NZ
        self.rc = (np.arange(NR) + 0.5) * self.DR
        self.zc = (np.arange(NZ) + 0.5) * self.DZ
        self.dr_t, self.dz_t = R / TR, H / TZ
        self.rt = (np.arange(TR) + 0.5) * self.dr_t
        self.zt = (np.arange(TZ) + 0.5) * self.dz_t
        self.VC = (2 * np.pi * self.rt[:, None] * self.dr_t * self.dz_t) * np.ones((1, TZ))  # mm^3

    def regions(self, r, z, depth, Dt):
        zc0 = self.skin + depth + Dt / 2
        tum = (r[:, None] ** 2 + (z[None, :] - zc0) ** 2) <= (Dt / 2) ** 2
        skin = np.broadcast_to(z[None, :] < self.skin, tum.shape) & ~tum
        return tum, skin

    def light(self, lam, spot, depth, Dt, mua_gnr, g=0.9, n_in=1.4):
        """absorbed power density (W/m^3) on the thermal grid for 1 W/cm^2 incident irradiance"""
        tum, skin = self.regions(self.rc, self.zc, depth, Dt)
        mua = np.full((self.NR, self.NZ), MUA[lam]["fat"])
        musr = np.full((self.NR, self.NZ), SCAT["fat"][0] * (lam / 500) ** -SCAT["fat"][1])
        mua[skin] = MUA[lam]["skin"]; musr[skin] = SCAT["skin"][0] * (lam / 500) ** -SCAT["skin"][1]
        mua[tum] = MUA[lam]["tum"] + mua_gnr; musr[tum] = SCAT["tum"][0] * (lam / 500) ** -SCAT["tum"][1]
        P = 0.01 * np.pi * (spot / 2) ** 2                               # 1 W/cm^2 -> W over the beam
        o = dp1.solve(self.R, self.H, self.NR, self.NZ, mua, musr / (1 - g),
                      np.full((self.NR, self.NZ), g), spot / 2, P=P, n_in=n_in)
        vol = 2 * np.pi * self.rc[:, None] * self.DR * self.DZ
        f = (self.NR // self.TR, self.NZ // self.TZ)
        E = (o["Q"] * vol).reshape(self.TR, f[0], self.TZ, f[1]).sum((1, 3))
        return E / (2 * np.pi * self.rt[:, None] * self.dr_t * self.dz_t) * 1e9, o["absorbed"]

    def thermal_maps(self, depth, Dt, perf):
        tum, skin = self.regions(self.rt, self.zt, depth, Dt)
        k = np.full((self.TR, self.TZ), THERM["fat"][0])
        rhoc = np.full((self.TR, self.TZ), THERM["fat"][1])
        k[skin], rhoc[skin] = THERM["skin"]; k[tum], rhoc[tum] = THERM["tum"]
        return k, rhoc, np.full((self.TR, self.TZ), perf * RHOC_B), tum, skin

    def heat_fields(self, Q, k, rhoc, wrc, t_end, dt=None, every=10.0, h_top=10.0):
        """temperature rise (K) above the baseline for a unit irradiance; deep boundaries held at baseline"""
        Rm, Hm = self.R * 1e-3, self.H * 1e-3
        dr, dz = Rm / self.TR, Hm / self.TZ
        rf = np.arange(self.TR + 1) * dr
        Ar = 2 * np.pi * rf[1:-1, None] * dz
        Az = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)[:, None]
        V = Az * dz
        Gr = (2 * k[1:] * k[:-1] / (k[1:] + k[:-1])) * Ar / dr
        Gz = (2 * k[:, 1:] * k[:, :-1] / (k[:, 1:] + k[:, :-1])) * Az / dz
        ut = Az[:, 0] / (1 / h_top + dz / 2 / k[:, 0])
        ub = Az[:, 0] * k[:, -1] / (dz / 2)
        us = 2 * np.pi * Rm * dz * k[-1, :] / (dr / 2)
        # explicit scheme: choose a time step well inside the stability limit of the finest cell
        if dt is None:
            dmin = min(dr, dz)
            dt_max = float((rhoc * dmin ** 2 / (4.0 * k)).min())
            dt = min(0.4, 0.4 * dt_max)
            dt = every / max(1, int(np.ceil(every / dt)))        # make `every` an exact multiple
        C = rhoc * V; T = np.zeros((self.TR, self.TZ)); QV = Q * V
        frames = []; n_every = max(1, int(round(every / dt)))
        for n in range(int(round(t_end / dt)) + 1):
            if n % n_every == 0: frames.append(T.copy())
            q = QV - wrc * V * T
            fr = Gr * (T[1:] - T[:-1]); q[:-1] += fr; q[1:] -= fr
            fz = Gz * (T[:, 1:] - T[:, :-1]); q[:, :-1] += fz; q[:, 1:] -= fz
            q[:, 0] -= ut * T[:, 0]; q[:, -1] -= ub * T[:, -1]; q[-1, :] -= us * T[-1, :]
            T = T + dt * q / C
        return np.array(frames)

    def session(self, lam, I, spot, depth, Dt, mua_gnr, perf, h, t_end, every=10.0, T0=37.0):
        k, rhoc, wrc, tum, skin = self.thermal_maps(depth, Dt, perf)
        Q, absorbed = self.light(lam, spot, depth, Dt, mua_gnr)
        F = self.heat_fields(Q, k, rhoc, wrc, t_end=t_end, every=every, h_top=h)
        return T0 + I * F, tum, skin, absorbed


def pct(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])
