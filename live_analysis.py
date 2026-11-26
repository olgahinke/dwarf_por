#!/usr/bin/env python3
"""
Analysis of a dwarf orbiting a LIVE (particle) Milky Way -- MOND or DM -- in PoR/RAMSES.

Replaces plotting_simple() and the host/tidal helpers.  Differences that matter:
  * everything is done in numpy, in ONE frame: host-centred (position AND velocity)
  * satellite selected by particle ID (> N_host), not by file order (wrong for ncpu>1)
  * host enclosed mass M(<r) is measured around the host centre, smoothed once per
    snapshot; d ln g / d ln r comes analytically from it (no noisy finite differences)
  * MOND (Asencio) tidal radius for MOND runs, Newtonian Jacobi radius for DM runs
  * r_J and bound mass are iterated together (bound mass, not total satellite mass)
  * --bound tidal (default): bound = inside the iterated tidal radius, same rule for MOND and DM
    --bound energy: also an energy criterion (Newtonian or MOND+EFE gravity by --mond / --dm)
  * stellar observables (r50, sigma, profiles) can use stars only (DM-dwarf runs)
  * snapshots are processed in parallel and nothing large is kept in memory;
    movie frames are small sub-sampled files written to disk
Usage (HPC):
  python3 live_analysis.py --folder /lustre/hinke/run/ --first 1 --last 60 --n-host 915000 --mond --jobs 8 --dt 100 --out results_mond.npz --frames
  python3 live_analysis.py ... --dm --disc-mass-max 2e5 --star-mass-max 150 ...
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
try:
    from scipy.integrate import cumulative_trapezoid
except ImportError:                      # scipy < 1.6
    from scipy.integrate import cumtrapz as cumulative_trapezoid

G_KPC = 4.30091e-6          # kpc (km/s)^2 / Msun
A0_KPC = 3703.0             # (km/s)^2 / kpc   (1.2e-10 m/s^2)


def nu(y):
    return 0.5 + np.sqrt(0.25 + 1.0 / np.maximum(y, 1e-30))


def v_inf(M):               # Brada & Milgrom asymptotic speed [km/s], M in Msun
    return (G_KPC * M * A0_KPC) ** 0.25


# ----------------------------------------------------------------------
# Loading (pynbody only used here; everything after is plain numpy)
# ----------------------------------------------------------------------
def load_snapshot_pynbody(path):
    import pynbody as pn
    s = pn.load(path)
    d = s.dm if len(s.dm) else s
    out = dict(pos=np.asarray(d['pos'].in_units('kpc'), float),
               vel=np.asarray(d['vel'].in_units('km s^-1'), float),
               mass=np.asarray(d['mass'].in_units('Msol'), float),
               id=np.asarray(d['iord']).astype(np.int64))
    try:
        out['time'] = float(s.properties['time'].in_units('Myr'))
    except Exception:
        out['time'] = np.nan
    return out


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------
def shrinking_sphere(pos, mass, r0=None, shrink=0.7, nmin=100):
    c = np.average(pos, weights=mass, axis=0)
    r = np.linalg.norm(pos - c, axis=1).max() if r0 is None else r0
    nmin = max(int(nmin), 3)
    while True:
        sel = np.linalg.norm(pos - c, axis=1) < r
        if sel.sum() < nmin:
            return c
        c = np.average(pos[sel], weights=mass[sel], axis=0)
        r *= shrink


class HostModel:
    """Spherical enclosed-mass model of the live host, measured around its centre."""

    def __init__(self, r, m, rmin=0.3, nbins=80, r_ref=1e4):
        rmax = float(r.max())
        edges = np.geomspace(rmin, rmax * 1.0001, nbins + 1)
        m_in = float(m[r < rmin].sum())
        h, _ = np.histogram(r, bins=edges, weights=m)
        Mc = np.maximum(m_in + np.cumsum(h), m.min())
        x, y = np.log(edges[1:]), np.log(Mc)
        self._f = PchipInterpolator(x, y, extrapolate=False)
        self._d = self._f.derivative()
        self._x0, self._x1, self._y0, self._y1 = x[0], x[-1], y[0], y[-1]
        self.rmax, self.r_ref, self.M_tot = rmax, r_ref, float(m.sum())
        self._phi = {}

    def M(self, r):
        r = np.asarray(r, float)
        lx = np.log(r)
        inside = self._f(np.clip(lx, self._x0, self._x1))
        low = self._y0 + 3.0 * (lx - self._x0)           # M ~ r^3 inside first bin
        return np.exp(np.where(lx < self._x0, low, inside))

    def slope(self, r):                                    # d ln M / d ln r
        lx = np.log(np.asarray(r, float))
        s = self._d(np.clip(lx, self._x0, self._x1))
        s = np.where(lx < self._x0, 3.0, s)
        return np.where(lx > self._x1, 0.0, s)

    def g(self, r, mond):
        r = np.asarray(r, float)
        gN = G_KPC * self.M(r) / r ** 2
        return gN * nu(gN / A0_KPC) if mond else gN

    def dlng_dlnr(self, r, mond):
        s = self.slope(r) - 2.0
        if not mond:
            return s
        g = self.g(r, True)
        return s * (g + A0_KPC) / (g + 2 * A0_KPC)

    def phi(self, r, mond):
        if mond not in self._phi:
            rg = np.geomspace(0.01, self.r_ref, 4000)
            c = cumulative_trapezoid(self.g(rg, mond), rg, initial=0.0)
            self._phi[mond] = (rg, c - c[-1])              # phi(r_ref) = 0
        rg, ph = self._phi[mond]
        return np.interp(np.log(r), np.log(rg), ph)


def tidal_radius(host, R, m, mond):
    """MOND: Asencio+2022 / Zhao&Tian 2006.  DM: Newtonian Jacobi radius
    r_J = (G m / (g/R - dg/dR))^(1/3)   (= R (m/3M)^(1/3) for a point mass)."""
    g = float(host.g(R, mond))
    s = float(host.dlng_dlnr(R, mond))                     # d ln g / d ln R  (<0)
    dgdr = g * s / R
    if mond:
        alpha = -s
        Geff = G_KPC * (g + A0_KPC) / g
        sq = np.sqrt((g + A0_KPC) / (g + 2 * A0_KPC))
        bracket = (2 - alpha) / (3 - alpha) * Geff * m / abs(dgdr)
        return (2.0 / 3.0) * sq * bracket ** (1 / 3) if bracket > 0 else np.nan
    return (G_KPC * m / (g / R - dgdr)) ** (1 / 3)


def g_self(r, Menc, R, Mh, mond, efe):
    gN = np.maximum(G_KPC * Menc / r ** 2, 1e-30)
    if not mond:
        return gN
    if not efe:
        return gN * nu(gN / A0_KPC)
    gNe = G_KPC * Mh / R ** 2
    y = np.where(gN > gNe, gN / A0_KPC + gNe ** 2 / (3 * gN * A0_KPC),
                 gNe / A0_KPC + gN ** 2 / (3 * gNe * A0_KPC))
    return gN * nu(y)


def energy_bound(pos, vel, mass, c, vc, r_edge, R, Mh, mond, efe):
    rel = pos - c
    r = np.linalg.norm(rel, axis=1)
    o = np.argsort(r)
    rs, Mc = r[o], np.cumsum(mass[o])
    rg = np.geomspace(max(rs[0], 1e-3), r_edge, 400)
    g = g_self(rg, np.interp(rg, rs, Mc), R, Mh, mond, efe)
    pg = cumulative_trapezoid(g, rg, initial=0.0)
    pg -= pg[-1]
    phi = np.interp(r, rg, pg, left=pg[0], right=0.0)
    KE = 0.5 * np.sum((vel - vc) ** 2, axis=1)
    return KE + phi < 0.0


def find_bound(pos, vel, mass, host, mond, efe, seed=None, r_seed=None,
               min_particles=50, max_iter=15, tol=0.01, use_energy=True):
    """Iterate centre, r_J (with the BOUND mass) and the energy criterion.
    pos/vel are host-centred and contain satellite particles only."""
    if seed is None:
        c = shrinking_sphere(pos, mass, nmin=50)
    else:
        near = np.linalg.norm(pos - seed, axis=1) < r_seed
        if near.sum() < min_particles:
            return None
        c = shrinking_sphere(pos[near], mass[near], r0=r_seed, nmin=min(50, near.sum() // 2))
    m_b, rJ, conv, sel = float(mass.sum()), np.nan, False, None
    for _ in range(max_iter):
        R = float(np.linalg.norm(c))
        rJ = tidal_radius(host, R, m_b, mond)
        if not np.isfinite(rJ) or rJ <= 0:
            return None
        sel = np.linalg.norm(pos - c, axis=1) < rJ
        if sel.sum() < min_particles:
            return None
        inner = np.linalg.norm(pos - c, axis=1) < 0.3 * rJ
        inner = inner if inner.sum() >= 10 else sel
        vc = np.average(vel[inner], weights=mass[inner], axis=0)
        if use_energy:
            sel &= energy_bound(pos, vel, mass, c, vc, rJ, R, float(host.M(R)), mond, efe)
            if sel.sum() < min_particles:
                return None
        m_new = float(mass[sel].sum())
        c = shrinking_sphere(pos[sel], mass[sel], r0=rJ, nmin=min(50, sel.sum() // 2))
        done = abs(m_new - m_b) / (m_b + 1e-30) < tol
        m_b = m_new
        if done:
            conv = True
            break
    inner = np.linalg.norm(pos - c, axis=1) < 0.3 * rJ
    inner = inner & sel
    inner = inner if inner.sum() >= 10 else sel
    vc = np.average(vel[inner], weights=mass[inner], axis=0)
    return dict(c=c, vc=vc, mask=sel, M=m_b, rJ=float(rJ), converged=conv)


def find_remnant(pos, vel, mass, host, mond, efe, search_radius=2.0, min_particles=50):
    """Fallback when nothing is bound at the tidal-radius centre: densest clump."""
    tree = cKDTree(pos)
    counts = tree.query_ball_point(pos, r=search_radius, return_length=True)
    if counts.max() < min_particles:
        return None
    return find_bound(pos, vel, mass, host, mond, efe, seed=pos[np.argmax(counts)],
                      r_seed=search_radius, min_particles=min_particles)


def bound_dwarf(pos, vel, mass, host, mond, c0=None, nmin=50, max_iter=20, tol=0.01):
    """Simple 'tidal' bound set: iterate centre and tidal radius together (r_J computed with the
    mass inside r_J); bound = everything inside r_J.  No energy criterion, so identical for
    MOND and DM runs.  pos/vel are host-centred, satellite particles only."""
    c = shrinking_sphere(pos, mass, nmin=nmin) if c0 is None else c0
    m_est, done = float(mass.sum()), False
    for _ in range(max_iter):
        R = float(np.linalg.norm(c))
        rJ = tidal_radius(host, R, m_est, mond)
        if not (np.isfinite(rJ) and rJ > 0):
            return None
        mask = np.linalg.norm(pos - c, axis=1) < rJ
        if mask.sum() < nmin:
            return None
        m_new = float(mass[mask].sum())
        c = np.average(pos[mask], weights=mass[mask], axis=0)
        done = abs(m_new - m_est) < tol * m_est
        m_est = m_new
        if done:
            break
    vc = np.average(vel[mask], weights=mass[mask], axis=0)
    return dict(c=c, vc=vc, mask=mask, M=m_est, rJ=float(rJ), converged=done)


# ----------------------------------------------------------------------
# Observables
# ----------------------------------------------------------------------
def lagrangian_radii(rel_pos, mass, fracs=(0.5, 0.9, 0.99)):
    r = np.linalg.norm(rel_pos, axis=1)
    o = np.argsort(r)
    cm = np.cumsum(mass[o])
    return [float(np.interp(f * cm[-1], cm, r[o])) for f in fracs]


def density_profile(rel_pos, mass, edges):
    r = np.linalg.norm(rel_pos, axis=1)
    h, _ = np.histogram(r, bins=edges, weights=mass)
    vol = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    return np.sqrt(edges[1:] * edges[:-1]), h / vol


def dispersion_profile(pos, vel, c, vc, edges, min_particles=20):
    rel, rv = pos - c, vel - vc
    r = np.linalg.norm(rel, axis=1)
    L = np.cross(c, vc)
    L_hat = L / np.linalg.norm(L) if np.linalg.norm(L) > 0 else np.array([0, 0, 1.0])
    n = len(edges) - 1
    out = {k: np.full(n, np.nan) for k in ("los", "r", "t1", "t2", "beta")}
    cnt = np.zeros(n, int)
    for j in range(n):
        sh = (r >= edges[j]) & (r < edges[j + 1])
        cnt[j] = sh.sum()
        if cnt[j] < min_particles:
            continue
        rh = rel[sh] / np.maximum(r[sh], 1e-10)[:, None]
        v = rv[sh]
        t2 = L_hat - np.sum(L_hat * rh, axis=1)[:, None] * rh
        t2 /= np.maximum(np.linalg.norm(t2, axis=1, keepdims=True), 1e-10)
        t1 = np.cross(t2, rh)
        t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-10)
        sr, s1, s2 = np.std(np.sum(v * rh, 1)), np.std(np.sum(v * t1, 1)), np.std(np.sum(v * t2, 1))
        out["r"][j], out["t1"][j], out["t2"][j] = sr, s1, s2
        out["beta"][j] = 1.0 - (s1 ** 2 + s2 ** 2) / (2 * sr ** 2 + 1e-10)
        out["los"][j] = np.std(v[:, 2])
    out["n"] = cnt
    return out


# ----------------------------------------------------------------------
# One snapshot
# ----------------------------------------------------------------------
def analyse_snapshot(task):
    i, cfg = task
    d = cfg["loader"](os.path.join(cfg["folder"], f"output_{i:05d}"))
    pos, vel, mass, ids = d["pos"], d["vel"], d["mass"], d["id"]
    mond, efe = cfg["mond"], cfg["efe"]

    sat = ids > cfg["N_host"]
    if sat.sum() == 0 or (~sat).sum() == 0:
        raise RuntimeError(f"output {i}: could not split host/satellite by id > {cfg['N_host']}")

    # --- host centre (position + velocity); everything below is host-centred
    hp, hv, hm = pos[~sat], vel[~sat], mass[~sat]
    cen = hm < cfg["disc_mass_max"] if cfg["disc_mass_max"] else np.ones(len(hm), bool)
    c_h = shrinking_sphere(hp[cen], hm[cen], r0=cfg["cutoff_host"], nmin=100)
    near = cen & (np.linalg.norm(hp - c_h, axis=1) < 5.0)
    near = near if near.sum() >= 20 else cen
    v_h = np.average(hv[near], weights=hm[near], axis=0)
    pos = pos - c_h
    vel = vel - v_h
    hp, hv = pos[~sat], vel[~sat]
    sp, sv, sm = pos[sat], vel[sat], mass[sat]

    host = HostModel(np.linalg.norm(hp, axis=1), hm)
    t = d["time"] if np.isfinite(d["time"]) else (i - cfg["first"]) * cfg["dt"]

    # --- bound satellite
    remnant = False
    if cfg["bound_mode"] == "tidal":      # simple: inside the iterated tidal radius
        res_b = bound_dwarf(sp, sv, sm, host, mond)
    else:                                  # tidal radius + energy criterion + remnant fallback
        res_b = find_bound(sp, sv, sm, host, mond, efe)
        m0 = cfg["M_sat_initial"] if cfg["M_sat_initial"] else float(sm.sum())
        if res_b is None or res_b["M"] < cfg["min_mass_fraction"] * m0:
            res_r = find_remnant(sp, sv, sm, host, mond, efe)
            if res_r is not None:
                res_b, remnant = res_r, True
    out = dict(i=i, t=t, M_host=host.M_tot, c_host_raw=c_h, v_host_raw=v_h, remnant=remnant)
    sedges = np.logspace(np.log10(0.05), np.log10(cfg["cutoff_sat"]), 26)
    hedges = np.geomspace(0.3, cfg["cutoff_host"], 61)
    out["r_host_bins"], out["rho_host"] = density_profile(hp, hm, hedges)
    nan = np.full(25, np.nan)
    keys = ("los", "r", "t1", "t2", "beta")

    if res_b is None:
        out.update(M_bound=0.0, N_bound=0, rJ=np.nan, converged=False, R_sat=np.nan, v_sat=np.nan, E_orb=np.nan,
                   r50=np.nan, r90=np.nan, r99=np.nan, sigma3d=np.nan, alpha=np.nan, beta_t=np.nan,
                   c_sat=np.full(3, np.nan), v_sat_vec=np.full(3, np.nan), rho_sat=nan.copy(),
                   r_sat_bins=np.sqrt(sedges[1:] * sedges[:-1]), n_prof=np.zeros(25, int),
                   **{"prof_" + k: nan.copy() for k in keys})
        return _finish(out, cfg, hp, sp, sv, None, np.zeros(len(sp), bool))

    c, vc, bm = res_b["c"], res_b["vc"], res_b["mask"]
    R = float(np.linalg.norm(c))
    star = (sm < cfg["star_mass_max"]) if cfg["star_mass_max"] else np.ones(len(sm), bool)
    obs = bm & star
    if obs.sum() < 10:
        obs = bm
    r50, r90, r99 = lagrangian_radii(sp[obs] - c, sm[obs])
    sig = float(np.sqrt(sum(np.std(sv[obs][:, k]) ** 2 for k in range(3))))
    prof = dispersion_profile(sp[obs], sv[obs], c, vc, sedges)
    rb, rho = density_profile(sp[obs] - c, sm[obs], sedges)
    Mh_R = float(host.M(R))
    alpha = beta_t = np.nan
    if mond:   # Brada & Milgrom tidal parameters; only meaningful for MOND
        alpha = (sig * R / (r99 * v_inf(Mh_R))) ** (2 / 3)
        beta_t = sig ** 2 * R / (v_inf(Mh_R) ** 2 * r99)
    out.update(M_bound=res_b["M"], N_bound=int(bm.sum()), rJ=res_b["rJ"], converged=res_b["converged"],
               R_sat=R, v_sat=float(np.linalg.norm(vc)), c_sat=c, v_sat_vec=vc,
               E_orb=float(0.5 * vc @ vc + host.phi(R, mond)), r50=r50, r90=r90, r99=r99,
               sigma3d=sig, alpha=alpha, beta_t=beta_t, rho_sat=rho, r_sat_bins=rb,
               n_prof=prof["n"], **{"prof_" + k: prof[k] for k in keys})
    return _finish(out, cfg, hp, sp, sv, c, bm)


def _finish(out, cfg, hp, sp, sv, c, bm):
    if cfg["frames_dir"]:
        rng = np.random.default_rng(out["i"])
        nh = min(cfg["n_frame_host"], len(hp))
        ns = min(cfg["n_frame_sat"], len(sp))
        ih = rng.choice(len(hp), nh, replace=False)
        isat = rng.choice(len(sp), ns, replace=False)
        np.savez(os.path.join(cfg["frames_dir"], f"frame_{out['i']:05d}.npz"),
                 host=hp[ih].astype(np.float32), sat=sp[isat].astype(np.float32),
                 bound=bm[isat], c_sat=np.zeros(3) if c is None else c,
                 t=out["t"], M_bound=out["M_bound"])
    return out


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------
def run_analysis(folder, first, last, N_host, mond=True, efe=True, jobs=4, dt=100.0,
                 star_mass_max=None, disc_mass_max=None, cutoff_host=400.0, cutoff_sat=20.0,
                 min_mass_fraction=0.05, frames=False, n_frame_host=20000, n_frame_sat=20000,
                 loader=load_snapshot_pynbody, bound_mode="tidal"):
    folder = folder if folder.endswith("/") else folder + "/"
    frames_dir = os.path.join(folder, "frames") if frames else None
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
    # initial satellite mass from the first snapshot (needed for the 'remnant' fallback)
    d0 = loader(os.path.join(folder, f"output_{first:05d}"))
    M0 = float(d0["mass"][d0["id"] > N_host].sum())
    print(f"satellite: {(d0['id'] > N_host).sum()} particles, {M0:.3e} Msun; "
          f"host: {(d0['id'] <= N_host).sum()} particles")
    if star_mass_max:
        sat0 = d0["id"] > N_host
        is_star = d0["mass"][sat0] < star_mass_max
        print(f"stars (mass < {star_mass_max:g}): {is_star.sum()}, other satellite particles: {(~is_star).sum()}")
        if is_star.all():
            print("WARNING: no non-star satellite particles found; check --star-mass-max")
    del d0
    cfg = dict(folder=folder, N_host=N_host, mond=mond, efe=efe, loader=loader, dt=dt, first=first,
               bound_mode=bound_mode,
               star_mass_max=star_mass_max, disc_mass_max=disc_mass_max, cutoff_host=cutoff_host,
               cutoff_sat=cutoff_sat, min_mass_fraction=min_mass_fraction, frames_dir=frames_dir,
               n_frame_host=n_frame_host, n_frame_sat=n_frame_sat, M_sat_initial=M0)
    tasks = [(i, cfg) for i in range(first, last + 1)]
    if jobs <= 1:
        results = [analyse_snapshot(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            results = list(ex.map(analyse_snapshot, tasks))
    return stack(results)


def stack(results):
    res = {k: np.array([r[k] for r in results]) for k in results[0]}
    return res


def make_movie(frames_dir, out_mp4, lim=300.0, fps=4):
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
    files = sorted(glob.glob(os.path.join(frames_dir, "frame_*.npz")))
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("x [kpc]"); ax.set_ylabel("y [kpc]")
    sh = ax.scatter([], [], s=1, c="gray", alpha=0.3, zorder=1)
    su = ax.scatter([], [], s=1, c="lightblue", alpha=0.5, zorder=2)
    sb = ax.scatter([], [], s=2, c="blue", zorder=3)
    sc = ax.scatter([], [], s=40, marker="x", c="red", zorder=4)
    txt = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top",
                  bbox=dict(boxstyle="round", fc="white", alpha=0.5))

    def update(k):
        f = np.load(files[k])
        sh.set_offsets(f["host"][:, :2])
        b = f["bound"]
        su.set_offsets(f["sat"][~b][:, :2]); sb.set_offsets(f["sat"][b][:, :2])
        sc.set_offsets(np.atleast_2d(f["c_sat"][:2]))
        txt.set_text(f"t = {float(f['t']):.0f} Myr   M_bound = {float(f['M_bound']):.2e} Msun")
        return sh, su, sb, sc, txt

    anim = FuncAnimation(fig, update, frames=len(files), blit=False)
    try:
        anim.save(out_mp4, writer=FFMpegWriter(fps=fps, codec="libx264"), dpi=120)
    except Exception as e:   # no ffmpeg on the node
        out_gif = out_mp4.rsplit(".", 1)[0] + ".gif"
        print(f"ffmpeg unavailable ({e}); writing {out_gif}")
        anim.save(out_gif, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", required=True)
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--n-host", type=int, required=True, help="number of host particles (ids 1..N_host)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--mond", action="store_true")
    g.add_argument("--dm", action="store_true")
    p.add_argument("--no-efe", action="store_true", help="energy mode only: switch off the EFE")
    p.add_argument("--bound", choices=["tidal", "energy"], default="tidal",
                   help="tidal: bound = inside the iterated tidal radius (same for MOND and DM, default); "
                        "energy: additionally apply an energy criterion + remnant search")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--dt", type=float, default=100.0, help="fallback output spacing [Myr]")
    p.add_argument("--star-mass-max", type=float, default=None,
                   help="particles lighter than this are 'stars' (DM-dwarf runs)")
    p.add_argument("--disc-mass-max", type=float, default=None,
                   help="host centre from particles lighter than this (disc; DM runs)")
    p.add_argument("--frames", action="store_true", help="write sub-sampled frames for a movie")
    p.add_argument("--movie", default=None, help="mp4 path (needs --frames)")
    p.add_argument("--lim", type=float, default=300.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = run_analysis(a.folder, a.first, a.last, a.n_host, mond=a.mond, efe=not a.no_efe, jobs=a.jobs,
                       dt=a.dt, star_mass_max=a.star_mass_max, disc_mass_max=a.disc_mass_max, frames=a.frames,
                       bound_mode=a.bound)
    np.savez(a.out, **res)
    print("saved", a.out)
    if a.movie and a.frames:
        make_movie(os.path.join(a.folder.rstrip("/"), "frames"), a.movie, lim=a.lim)


if __name__ == "__main__":
    main()
