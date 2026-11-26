#!/usr/bin/env python3
"""
check_equilibrium.py  -  is my isolated host (MW alone) in a quasi-steady state?

  python check_equilibrium.py --folder /path/to/run --label MOND --mond --disc-mass-max 1e5 --jobs 8
  python check_equilibrium.py --folder /path/to/run --label DM   --disc-mass-max 1e5 --jobs 8

Reads output_XXXXX with pynbody (positions kpc, velocities km/s, masses Msun, time Myr),
measures per snapshot, and reports drift per Gyr over the last --window Gyr:

  monopole  M(<r), v_c(r)  at r = 5, 8, 10, 30, 100, 250 kpc   (what matters for the orbits)
  disc      sigma_R, sigma_phi, sigma_z, median|z|, mean v_phi, effective scale length (R=6-10 kpc, 2-12 kpc)
  bar       A2 (R<6 kpc), its phase, pattern speed Omega_p
  sanity    COM drift of everything, total angular momentum

Disc particles = mass < --disc-mass-max (separates disc from the heavier DM halo particles).
Energy is not computed (needs the code's potential); L and COM drift are the proxies.

Drift thresholds (per Gyr):  monopole / v_c 2 %,  disc quantities 5 %,  A2 10 %.
"""
import argparse
import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

G = 4.30091e-6            # kpc (km/s)^2 / Msun
A0 = 3703.0               # (km/s)^2 / kpc   (1.2e-10 m/s^2)
OMEGA_CONV = 977.79       # (km/s/kpc) per (rad/Myr)
R_MONO = (5.0, 8.0, 10.0, 30.0, 100.0, 150.0, 300.0, 500.0)   # 300-500: where the dwarf starts
THR = dict(mono=2.0, disc=5.0, bar=10.0)


def nu(y):
    y = np.maximum(y, 1e-30)
    return 0.5 + np.sqrt(0.25 + 1.0 / y)


# ───────────────────────────── loading ─────────────────────────────
def load_snapshot(path):
    """Particles only. Edit this function if your pynbody setup differs."""
    import pynbody
    s = pynbody.load(path)
    fams = [f for f in (s.dm, s.star) if len(f)]
    if not fams:
        fams = [s]
    pos = np.concatenate([np.asarray(f["pos"].in_units("kpc")) for f in fams])
    vel = np.concatenate([np.asarray(f["vel"].in_units("km s^-1")) for f in fams])
    mass = np.concatenate([np.asarray(f["mass"].in_units("Msol")) for f in fams])
    t = float(s.properties["time"].in_units("Myr"))
    return pos, vel, mass, t


def analyse_path(args):
    path, disc_mass_max, mond = args
    pos, vel, m, t = load_snapshot(path)
    out = analyse_arrays(pos, vel, m, t, disc_mass_max, mond)
    out["path"] = path
    out["opts"] = (float(disc_mass_max), bool(mond), tuple(R_MONO))     # cache is valid only for these
    return out


# ───────────────────────────── per-snapshot analysis ─────────────────────────────
def analyse_arrays(pos, vel, m, t, disc_mass_max, mond):
    pos = np.asarray(pos, float); vel = np.asarray(vel, float); m = np.asarray(m, float)
    disc = m < disc_mass_max
    if disc.sum() < 1000:
    	raise RuntimeError(f"mass cut selects only {disc.sum()} of {len(m)} particles; "
                       f"unique masses: {np.unique(m)[:5]}")

    com_all = np.average(pos, axis=0, weights=m)
    vcom_all = np.average(vel, axis=0, weights=m)

    # centre on the disc (iterated sphere of 10 kpc)
    c = np.median(pos[disc], axis=0)               # median: immune to far-away outliers
    sel = disc
    for rad in (60.0, 40.0, 25.0, 15.0):           # shrink towards the disc centre
        s = disc & (np.linalg.norm(pos - c, axis=1) < rad)
        if s.sum() < 100:
            break
        c = np.average(pos[s], axis=0, weights=m[s])
    for _ in range(15):
        s = disc & (np.linalg.norm(pos - c, axis=1) < 10.0)
        if s.sum() < 100:
            break
        sel = s
        c = np.average(pos[sel], axis=0, weights=m[sel])
    v0 = np.average(vel[sel], axis=0, weights=m[sel])

    rel = pos - c
    vr_ = vel - v0
    r3 = np.linalg.norm(rel, axis=1)

    # disc plane: rotate L of the disc (r<15 kpc) onto z
    inn = disc & (r3 < 15.0)
    L = np.sum(m[inn, None] * np.cross(rel[inn], vr_[inn]), axis=0)
    n = L / np.linalg.norm(L)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = a - n * (a @ n); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    Rm = np.vstack([e1, e2, n])

    # monopole (all particles) and v_c
    Mr = np.array([m[r3 < r].sum() for r in R_MONO])
    gN = G * Mr / np.array(R_MONO) ** 2
    g = gN * nu(gN / A0) if mond else gN
    vc = np.sqrt(g * np.array(R_MONO))

    # disc quantities
    P = rel[disc] @ Rm.T
    V = vr_[disc] @ Rm.T
    md = m[disc]
    x, y, z = P.T
    R = np.hypot(x, y)
    phi = np.arctan2(y, x)
    vR = (x * V[:, 0] + y * V[:, 1]) / np.maximum(R, 1e-9)
    vp = (x * V[:, 1] - y * V[:, 0]) / np.maximum(R, 1e-9)
    vz = V[:, 2]

    ann = (R > 6) & (R < 10) & (np.abs(z) < 3.0)
    d = dict(sig_R=vR[ann].std(), sig_phi=vp[ann].std(), sig_z=vz[ann].std(),
             z_med=np.median(np.abs(z[ann])), vphi=vp[ann].mean(), N_ann=int(ann.sum()))

    # surface density and effective scale length
    edges = np.arange(0.0, 21.0, 1.0)
    cen = 0.5 * (edges[1:] + edges[:-1])
    inz = np.abs(z) < 5.0
    sig = np.array([md[inz & (R >= lo) & (R < hi)].sum() / (np.pi * (hi ** 2 - lo ** 2))
                    for lo, hi in zip(edges[:-1], edges[1:])])
    fit = (cen > 2) & (cen < 12) & (sig > 0)
    slope = np.polyfit(cen[fit], np.log(sig[fit]), 1)[0]
    d["Rd_eff"] = -1.0 / slope if slope < 0 else np.nan

    # bar: A2 of R<6 kpc, plus radial profile
    inb = R < 6.0
    mc = md[inb] * np.exp(2j * phi[inb])
    S = mc.sum()
    d["A2_inner"] = abs(S) / md[inb].sum()
    d["phase2"] = np.angle(S)                     # = 2*phi_bar, kept un-halved for unwrapping
    d["N_inner"] = int(inb.sum())
    d["A2_floor"] = 0.89 / np.sqrt(max(inb.sum(), 1))
    a2r = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (R >= lo) & (R < hi)
        a2r.append(abs((md[b] * np.exp(2j * phi[b])).sum()) / max(md[b].sum(), 1e-30))
    d["A2_prof"] = np.array(a2r)

    Ltot = np.linalg.norm(np.sum(m[:, None] * np.cross(rel, vr_), axis=0))
    d.update(t=t, M=Mr, vc=vc, sigma_prof=sig, R_prof=cen,
             com=np.linalg.norm(com_all - com_all * 0), com_vec=com_all, vcom=np.linalg.norm(vcom_all),
             Ltot=Ltot, centre=c)
    return d


# ───────────────────────────── statistics ─────────────────────────────
def stack(results):
    results = sorted(results, key=lambda d: d["t"])
    t = np.array([d["t"] for d in results])
    S = {k: np.array([d[k] for d in results])
         for k in ("sig_R", "sig_phi", "sig_z", "z_med", "vphi", "Rd_eff", "A2_inner", "phase2",
                   "A2_floor", "Ltot", "vcom")}
    S["M"] = np.array([d["M"] for d in results])
    S["vc"] = np.array([d["vc"] for d in results])
    S["com"] = np.array([np.linalg.norm(d["com_vec"] - results[0]["com_vec"]) for d in results])
    S["prof"] = [(d["R_prof"], d["sigma_prof"]) for d in results]
    S["A2_prof"] = np.array([d["A2_prof"] for d in results])
    return t, S


def drift(t_myr, y, window_gyr):
    """(mean over window, drift in %/Gyr from a linear fit, change vs first snapshot in %)."""
    t = t_myr / 1000.0
    w = t >= t[-1] - window_gyr
    if w.sum() < 3:
        return np.nan, np.nan, np.nan
    mean = np.nanmean(y[w])
    slope = np.polyfit(t[w], y[w], 1)[0]
    return mean, 100.0 * slope / mean, 100.0 * (mean - y[0]) / y[0]


def pattern_speed(t_myr, phase2, window_gyr):
    """Omega_p in km/s/kpc from unwrapped 2*phi; valid only if Omega*dt < pi/2 between outputs."""
    ph = 0.5 * np.unwrap(phase2)
    t = t_myr
    w = t >= t[-1] - window_gyr * 1000.0
    if w.sum() < 3:
        return np.nan, np.nan, np.nan
    om = np.polyfit(t[w], ph[w], 1)[0] * OMEGA_CONV
    dt = np.median(np.diff(t[w]))
    return om, dt, abs(om) * dt / OMEGA_CONV      # Omega_p, median dt, rad turned per output


def report(label, results, window, mond):
    t, S = stack(results)
    lines = []
    P = lines.append
    P(f"=== {label}: {len(t)} snapshots, t = {t[0]:.0f} - {t[-1]:.0f} Myr, window = last {window:g} Gyr ===")
    P(f"{'quantity':<16}{'mean(window)':>14}{'drift %/Gyr':>13}{'vs t0 %':>10}{'limit':>8}   verdict")
    fails = []

    def row(name, y, thr, fmt="{:14.4g}"):
        mean, dr, ch = drift(t, y, window)
        if np.isnan(mean):
            P(f"{name:<16}{'too few points':>14}")
            return
        ok = abs(dr) < thr
        P(f"{name:<16}" + fmt.format(mean) + f"{dr:13.2f}{ch:10.2f}{thr:8.1f}   {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails.append(name)

    for i, r in enumerate(R_MONO):
        row(f"M(<{r:g}) Msun", S["M"][:, i], THR["mono"])
    for i, r in enumerate(R_MONO):
        row(f"v_c({r:g}) km/s", S["vc"][:, i], THR["mono"])
    row("sigma_R  8kpc", S["sig_R"], THR["disc"])
    row("sigma_phi 8kpc", S["sig_phi"], THR["disc"])
    row("sigma_z  8kpc", S["sig_z"], THR["disc"])
    row("median|z| kpc", S["z_med"], THR["disc"])
    row("<v_phi> 8kpc", S["vphi"], THR["disc"])
    row("R_d,eff kpc", S["Rd_eff"], THR["disc"])
    row("A2 (R<6 kpc)", S["A2_inner"], THR["bar"])
    P(f"   A2 noise floor ~ {np.mean(S['A2_floor']):.3f}; A2 max over run = {S['A2_inner'].max():.3f}")

    om, dt, turn = pattern_speed(t, S["phase2"], window)
    if np.isnan(om):
        P("Omega_p: too few points")
    else:
        warn = "" if dt <= 25.0 else ("   <-- NOT RELIABLE: outputs %.0f Myr apart; a bar at ~40 km/s/kpc turns ~%.1f rad "
                                      "per output and aliases. Set delta_tout <~ 20 Myr" % (dt, 40.0 / OMEGA_CONV * dt))
        P(f"Omega_p = {om:.1f} km/s/kpc   (median dt = {dt:.1f} Myr, {turn:.2f} rad per output){warn}")

    P(f"COM drift of everything: {S['com'][-1]:.2f} kpc (max {S['com'].max():.2f}), "
      f"|v_com| = {S['vcom'][-1]:.2f} km/s; |L| change {100*(S['Ltot'][-1]/S['Ltot'][0]-1):.2f}%")
    P("")
    if fails:
        P("RESULT: NOT yet quasi-steady on: " + ", ".join(fails))
        P("        relax longer, or quantify the drift as a systematic before using this IC.")
    else:
        P("RESULT: all monitored quantities drift less than the limits in the last window.")
    return "\n".join(lines), t, S


# ───────────────────────────── plots ─────────────────────────────
def make_plot(label, t, S, fname):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tg = t / 1000.0
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    a = ax[0, 0]
    a.plot(tg, S["A2_inner"], "o-", ms=3, color="tab:blue")
    a.axhline(np.mean(S["A2_floor"]), ls=":", color="gray")
    a.set(xlabel="t [Gyr]", ylabel="A2 (R<6 kpc)", title="bar strength (dotted: noise)")
    a = ax[0, 1]
    for i, r in enumerate(R_MONO):
        a.plot(tg, S["M"][:, i] / S["M"][0, i], label=f"{r:g} kpc")
    a.set(xlabel="t [Gyr]", ylabel="M(<r) / M(<r, t0)", title="monopole"); a.legend(fontsize=7, ncol=2)
    a = ax[0, 2]
    for k, c in ((0, "tab:blue"), (len(t) // 2, "tab:orange"), (len(t) - 1, "tab:green")):
        a.plot(R_MONO, S["vc"][k], "o-", color=c, label=f"t={tg[k]:.2f} Gyr")
    a.set(xscale="log", xlabel="r [kpc]", ylabel="v_c [km/s]", title="circular speed"); a.legend(fontsize=8)
    a = ax[1, 0]
    for k, c in (("sig_R", "tab:blue"), ("sig_phi", "tab:orange"), ("sig_z", "tab:green")):
        a.plot(tg, S[k], label=k, color=c)
    a.set(xlabel="t [Gyr]", ylabel="km/s", title="dispersions, R = 6-10 kpc"); a.legend(fontsize=8)
    a = ax[1, 1]
    a.plot(tg, S["z_med"], color="tab:blue", label="median|z| [kpc]")
    a.plot(tg, S["Rd_eff"], color="tab:orange", label="R_d,eff [kpc]")
    a.set(xlabel="t [Gyr]", title="disc thickness / scale length"); a.legend(fontsize=8)
    a = ax[1, 2]
    for k, c in ((0, "tab:blue"), (len(t) - 1, "tab:green")):
        Rp, sp = S["prof"][k]
        a.semilogy(Rp, sp, "o-", ms=3, color=c, label=f"t={tg[k]:.2f} Gyr")
    a.set(xlabel="R [kpc]", ylabel="Sigma [Msun/kpc^2]", title="surface density"); a.legend(fontsize=8)
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    plt.close(fig)


# ───────────────────────────── main ─────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, help="directory containing output_XXXXX")
    ap.add_argument("--label", default="host")
    ap.add_argument("--mond", action="store_true", help="apply nu(y) to v_c")
    ap.add_argument("--disc-mass-max", type=float, default=2e5,
                    help="particles lighter than this [Msun] are disc (halo particles are heavier)")
    ap.add_argument("--window", type=float, default=1.5, help="Gyr at the end used for drift")
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=10 ** 9)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--cache", default=None, help="pickle with per-snapshot results (re-used on rerun)")
    a = ap.parse_args()

    dirs = sorted(glob.glob(os.path.join(a.folder, "output_[0-9]*")))
    dirs = [d for d in dirs if a.first <= int(d.rsplit("_", 1)[1]) <= a.last][:: a.every]
    if not dirs:
        sys.exit("no output_XXXXX directories found")

    cache = a.cache or os.path.join(a.folder, f"{a.label}_equilibrium.pkl")
    done = {}
    want = (float(a.disc_mass_max), bool(a.mond), tuple(R_MONO))
    if os.path.exists(cache):
        old = pickle.load(open(cache, "rb"))
        done = {d["path"]: d for d in old if d.get("opts") == want}
        if len(done) < len(old):
            print(f"cache: dropped {len(old) - len(done)} entries computed with other options (--mond, mass cut, radii)")
    todo = [d for d in dirs if d not in done]
    print(f"{len(dirs)} snapshots, {len(todo)} new")
    jobs = [(d, a.disc_mass_max, a.mond) for d in todo]
    if jobs:
        if a.jobs > 1:
            with ProcessPoolExecutor(a.jobs) as ex:
                new = list(ex.map(analyse_path, jobs))
        else:
            new = [analyse_path(j) for j in jobs]
        for d in new:
            done[d["path"]] = d
        pickle.dump(list(done.values()), open(cache, "wb"))
    results = [done[d] for d in dirs]

    text, t, S = report(a.label, results, a.window, a.mond)
    print(text)
    base = os.path.join(a.folder, f"{a.label}_equilibrium")
    open(base + ".txt", "w").write(text + "\n")
    make_plot(a.label, t, S, base + ".png")
    print(f"wrote {base}.txt and {base}.png")


if __name__ == "__main__":
    main()
