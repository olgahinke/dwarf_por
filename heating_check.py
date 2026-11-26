#!/usr/bin/env python3
"""
heating_check.py -- is the NUMERICAL heating of the dwarf by the (heavier) host particles significant?

Physics (impulse approximation, Spitzer / Binney & Tremaine): a dwarf particle moving with relative speed v_rel
through a bath of host particles of mass m_f and density rho_f receives random velocity kicks. The growth of its
mean-square velocity is

    d<v^2>/dt = 8 pi G^2 (m_f rho_f) lnLambda / v_rel          [m_f rho_f = sum_i m_i^2 / V_shell for mixed masses]

with lnLambda = ln(b_max / b_min), b_max = half-mass radius of the dwarf component (kicks from farther away are
tidal and shift the whole dwarf coherently), b_min = G (m_f + m_t) / v_rel^2.
The rate does not depend on the dwarf particle's own mass, so stars (low sigma) are hit hardest in relative terms.
For a virialised system the fractional energy gain is dE/|E| = d<v^2>/<v^2>, and the radius grows by about the same
fraction. That fraction is what the script reports (cumulative along the orbit).

What the script does
  1. reads host and dwarf tables (x y z vx vy vz m; kpc, km/s, Msun; CSV/whitespace, or DICE/Gadget-2 *.g2),
  2. measures the host's M(<r), 'm*rho' (= sum m^2 / V) and 3D dispersion in log-spaced shells,
  3. integrates an orbit (start radius, eccentricity as in orbit_setup.py: v_r = -e*vc, v_t = vc*sqrt(1-e^2))
     in the host's spherical potential (Newtonian, or --mond with the 'simple' interpolation),
  4. accumulates the heating along the orbit for each dwarf component and each host mass class.
     --soft EPS (kpc) sets b_min >= EPS: use the finest cell size of your run (boxlen/2^levelmax); a simulation cannot
     resolve encounters closer than that, and without --soft the numbers are the unsoftened worst case.

Limitations (read them): static spherical host, no dynamical friction, impulse approximation, one lnLambda.
This is the ARTEFACT estimate (two-body heating by massive host particles). Real tidal heating from the host's
smooth potential is not included, and is not an error of the simulation. The result is an order-of-magnitude
guide, accurate to a factor of a few; use it to decide whether lighter host particles are needed.

Usage
    python heating_check.py host.csv dwarf.csv --R0 500 --ecc 0.7 --tmax 4000
    python heating_check.py host.g2  dwarf.g2  --R0 500 --ecc 0.7 --mond
Options: --split-mass M   dwarf particles lighter than M [Msun] are 'stars', the others 'halo' (default: auto,
                          if the dwarf has exactly two distinct masses)
         --host-split M   host mass classes likewise (default: auto)
"""
import argparse
import struct

import numpy as np

G = 4.30091e-6            # kpc (km/s)^2 / Msun
A0 = 3702.8               # 1.2e-10 m/s^2 in (km/s)^2/kpc
MYR_PER_KPC_KMS = 977.79  # 1 kpc/(km/s) in Myr


# ----------------------------------------------------------------------------------------------- input
def read_table(path):
    with open(path) as f:
        first = ""
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                first = s
                break
    delim = "," if "," in first else ";" if ";" in first else None
    tokens = [t for t in (first.split(delim) if delim else first.split()) if t.strip()]
    try:
        float(tokens[0].replace("D", "E").replace("d", "e"))
        skip = 0
    except ValueError:
        skip = 1
    return np.loadtxt(path, comments="#", delimiter=delim, skiprows=skip, ndmin=2)


def read_gadget2(path, mass_unit=1e10):
    with open(path, "rb") as f:
        raw = f.read()
    end = "<" if struct.unpack("<i", raw[:4])[0] == 8 else ">"
    blocks, pos = {}, 0
    while pos < len(raw):
        (l1,) = struct.unpack(end + "i", raw[pos:pos + 4])
        if l1 != 8:
            raise SystemExit("not a Gadget format-2 file (block marker %d at byte %d)" % (l1, pos))
        name = raw[pos + 4:pos + 8].decode("ascii", "replace").strip()
        pos += 16
        (l2,) = struct.unpack(end + "i", raw[pos:pos + 4])
        blocks[name] = raw[pos + 4:pos + 4 + l2]
        pos += 4 + l2 + 4
    head = blocks["HEAD"]
    npart = struct.unpack(end + "6i", head[:24])
    massarr = struct.unpack(end + "6d", head[24:72])
    n = sum(npart)
    ndat = len(blocks["POS"]) // (3 * n)
    ft = np.dtype(end + ("f4" if ndat == 4 else "f8"))
    posv = np.frombuffer(blocks["POS"], dtype=ft).reshape(n, 3).astype(float)
    vel = np.frombuffer(blocks["VEL"], dtype=ft).reshape(n, 3).astype(float)
    mb = np.frombuffer(blocks["MASS"], dtype=ft).astype(float) if "MASS" in blocks else np.array([])
    m = np.empty(n)
    i = j = 0
    for t in range(6):
        if npart[t] == 0:
            continue
        if massarr[t] > 0:
            m[i:i + npart[t]] = massarr[t]
        else:
            m[i:i + npart[t]] = mb[j:j + npart[t]]
            j += npart[t]
        i += npart[t]
    return np.column_stack([posv, vel, m * mass_unit])


def load(path):
    if path.lower().endswith((".g2", ".gadget", ".gad")):
        return read_gadget2(path)
    d = read_table(path)
    if d.shape[1] < 7:
        raise SystemExit("%s: need columns x y z vx vy vz m" % path)
    return d[:, :7]


def shrinking_sphere(pos, mass, r0=300.0, r_min=5.0, shrink=0.9, iters=80):
    c = np.median(pos, axis=0)
    r = r0
    for _ in range(iters):
        sel = np.linalg.norm(pos - c, axis=1) < r
        if sel.sum() < 100:
            break
        c = np.average(pos[sel], axis=0, weights=mass[sel])
        r = max(r * shrink, r_min)
    return c


def mass_classes(m, split, min_ratio=3.0):
    """Split particles into at most two mass classes.
    --split-mass given: m >= split is class 1.
    Otherwise: split at the largest gap in log10(m) if that gap is a factor >= min_ratio (the masses may vary
    within a class); if there is no such gap, everything is one class."""
    if split is not None:
        cls = (m >= split).astype(int)
        return cls, "split at %.3g Msun (%d light, %d heavy)" % (split, np.sum(cls == 0), np.sum(cls == 1))
    lm = np.unique(np.round(np.log10(m), 3))
    if len(lm) < 2:
        return np.zeros(len(m), int), "one mass class (m = %.3g Msun)" % m.mean()
    gaps = np.diff(lm)
    k = int(np.argmax(gaps))
    if 10.0 ** gaps[k] < min_ratio:
        return (np.zeros(len(m), int),
                "one mass class (masses %.3g - %.3g Msun, no gap larger than a factor %g)" % (m.min(), m.max(), min_ratio))
    thr = 10.0 ** (0.5 * (lm[k] + lm[k + 1]))
    cls = (m >= thr).astype(int)
    return cls, "auto split at %.3g Msun (%d light, %d heavy; largest gap in mass is a factor %.1f)" % (
        thr, np.sum(cls == 0), np.sum(cls == 1), 10.0 ** gaps[k])


# ------------------------------------------------------------------------------------------------ host
class Host:
    def __init__(self, d, nbins=60, class_split=None):
        pos, vel, m = d[:, :3], d[:, 3:6], d[:, 6]
        self.centre = shrinking_sphere(pos, m)
        p = pos - self.centre
        r = np.linalg.norm(p, axis=1)
        inner = r < 20.0
        v = vel - np.average(vel[inner], axis=0, weights=m[inner])
        self.rmax = r.max()
        lo = max(np.percentile(r, 0.2), 0.3)
        edges = np.logspace(np.log10(lo), np.log10(self.rmax * 1.0001), nbins + 1)
        self.rc = np.sqrt(edges[:-1] * edges[1:])
        vol = 4.0 * np.pi / 3.0 * (edges[1:] ** 3 - edges[:-1] ** 3)
        idx = np.clip(np.digitize(r, edges) - 1, 0, nbins - 1)
        cls, self.class_desc = mass_classes(m, class_split)
        self.ncls = cls.max() + 1
        self.S = np.zeros((self.ncls, nbins))               # sum m^2 / V per class
        for c in range(self.ncls):
            sel = cls == c
            self.S[c] = np.bincount(idx[sel], weights=m[sel] ** 2, minlength=nbins) / vol
        msum = np.bincount(idx, weights=m, minlength=nbins)
        m2sum = np.bincount(idx, weights=m ** 2, minlength=nbins)
        self.mbar = np.where(msum > 0, m2sum / np.maximum(msum, 1e-30), m.mean())
        v2 = np.bincount(idx, weights=m * np.sum(v ** 2, axis=1), minlength=nbins) / np.maximum(msum, 1e-30)
        self.sig2 = np.where(msum > 0, v2, np.nan)
        # M(<r)
        o = np.argsort(r)
        self.r_sorted, self.cum = r[o], np.cumsum(m[o])
        self.mass_per_class = [m[cls == c].sum() for c in range(self.ncls)]
        self.mean_mass_per_class = [m[cls == c].mean() for c in range(self.ncls)]
        self.total = m.sum()
        ok = msum > 0
        self.lrc = np.log(self.rc[ok])
        self.lS = [np.log(np.maximum(self.S[c][ok], 1e-30)) for c in range(self.ncls)]
        self.has = [self.S[c][ok] > 0 for c in range(self.ncls)]
        self.sig2_ok = self.sig2[ok]
        self.mbar_ok = self.mbar[ok]

    def Menc(self, r):
        return np.interp(r, self.r_sorted, self.cum)

    def S_of_r(self, r):
        """m*rho per class at radius r (0 outside the host)"""
        if r > self.rmax:
            return np.zeros(self.ncls)
        lr = np.log(max(r, self.rc[0]))
        out = np.empty(self.ncls)
        for c in range(self.ncls):
            out[c] = np.exp(np.interp(lr, self.lrc, self.lS[c])) if self.S[c].max() > 0 else 0.0
        return out

    def sig2_of_r(self, r):
        lr = np.log(max(r, self.rc[0]))
        return float(np.interp(lr, self.lrc, self.sig2_ok))

    def mbar_of_r(self, r):
        lr = np.log(max(r, self.rc[0]))
        return float(np.interp(lr, self.lrc, self.mbar_ok))


def print_profile(host, radii=(5, 10, 20, 30, 50, 80, 120, 200)):
    """Host quantities that set the heating rate: rate ~ (m*rho) = sum m^2 / V."""
    print("Host profile (spherical shells).  heating rate ~ m*rho = sum(m^2)/V")
    print("   r[kpc]   m*rho [Msun^2/kpc^3]   <m> [Msun]   sigma_3D [km/s]")
    for r in radii:
        if r > host.rmax:
            print("  %7.0f   (beyond the host's last particle, r_max = %.0f kpc)" % (r, host.rmax))
            continue
        S = host.S_of_r(r).sum()
        print("  %7.0f   %18.3e   %10.3e   %14.1f" % (r, S, host.mbar_of_r(r), np.sqrt(host.sig2_of_r(r))))


def accel_fn(host, mond, eps=1.0):
    rg = np.logspace(np.log10(0.05), np.log10(max(host.rmax * 20, 5000.0)), 6000)
    M = host.Menc(rg)
    gN = G * M / (rg ** 2 + eps ** 2)
    if mond:
        y = np.maximum(gN / A0, 1e-30)
        g = gN * 0.5 * (1.0 + np.sqrt(1.0 + 4.0 / y))    # 'simple' interpolating function
    else:
        g = gN
    lrg = np.log(rg)
    return lambda r: float(np.interp(np.log(max(r, 0.05)), lrg, g))


# ----------------------------------------------------------------------------------------------- dwarf
def dwarf_groups(d, split):
    pos, vel, m = d[:, :3], d[:, 3:6], d[:, 6]
    cls, desc = mass_classes(m, split)
    groups = []
    names = ["stars", "halo"] if cls.max() == 1 else ["all particles"]
    for c, name in enumerate(names):
        sel = cls == c
        p, v, mm = pos[sel], vel[sel], m[sel]
        cen = shrinking_sphere(p, mm, r0=100.0, r_min=1.0)
        r = np.linalg.norm(p - cen, axis=1)
        o = np.argsort(r)
        cm = np.cumsum(mm[o]) / mm.sum()
        rh = r[o][np.searchsorted(cm, 0.5)]
        inside = r < rh
        vbar = np.average(v[inside], axis=0, weights=mm[inside])
        s2 = np.average(np.sum((v[inside] - vbar) ** 2, axis=1), weights=mm[inside])
        groups.append(dict(name=name, n=sel.sum(), mp=mm.mean(), mtot=mm.sum(), rh=rh, s2=s2))
    return groups, desc


# -------------------------------------------------------------------------------------------------- orbit
def integrate(host, groups, R0, ecc, tmax_myr, mond, dt_myr=0.1, lnL_floor=1.0, soft=0.0):
    acc = accel_fn(host, mond)
    vc = np.sqrt(acc(R0) * R0)
    x = np.array([R0, 0.0])
    v = np.array([-ecc * vc, vc * np.sqrt(1.0 - ecc ** 2)])
    dt = dt_myr / MYR_PER_KPC_KMS
    nsteps = int(tmax_myr / dt_myr)
    L0 = x[0] * v[1] - x[1] * v[0]
    heat = np.zeros((len(groups), host.ncls))            # cumulative d<v^2> per dwarf group and host class
    snap_every = max(nsteps // 8, 1)
    rows = []
    rmin, rmax_orb = R0, R0
    t_inside = 0.0
    a = -acc(np.hypot(*x)) * x / np.hypot(*x)
    for i in range(nsteps):
        v_half = v + 0.5 * dt * a
        x = x + dt * v_half
        r = np.hypot(*x)
        a = -acc(r) * x / r
        v = v_half + 0.5 * dt * a
        speed = np.hypot(*v)
        S = host.S_of_r(r)
        if S.sum() > 0:
            t_inside += dt_myr
            vrel = np.sqrt(speed ** 2 + host.sig2_of_r(r))
            mf = host.mbar_of_r(r)
            for gi, g in enumerate(groups):
                bmin = max(G * (mf + g["mp"]) / vrel ** 2, soft)
                lnL = max(np.log(g["rh"] / bmin), lnL_floor) if g["rh"] > bmin else 0.0
                heat[gi] += 8.0 * np.pi * G ** 2 * S * lnL / vrel * dt
        rmin, rmax_orb = min(rmin, r), max(rmax_orb, r)
        if (i + 1) % snap_every == 0 or i == nsteps - 1:
            rows.append(((i + 1) * dt_myr, r, speed, heat.sum(axis=1).copy()))
    L1 = x[0] * v[1] - x[1] * v[0]
    return dict(vc=vc, rows=rows, heat=heat, rmin=rmin, rmax=rmax_orb, t_inside=t_inside, dL=abs(L1 / L0 - 1.0))


def verdict(f):
    return "negligible" if f < 0.05 else "noticeable" if f < 0.20 else "SIGNIFICANT" if f < 0.5 else "SEVERE"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("host")
    ap.add_argument("dwarf")
    ap.add_argument("--R0", type=float, default=500.0, help="starting radius [kpc]")
    ap.add_argument("--ecc", type=float, default=0.7, help="v_r = -ecc*vc, v_t = vc*sqrt(1-ecc^2)")
    ap.add_argument("--tmax", type=float, default=4000.0, help="orbit time [Myr]")
    ap.add_argument("--mond", action="store_true", help="MOND (simple interpolation, a0=1.2e-10 m/s^2) orbit")
    ap.add_argument("--split-mass", type=float, default=None, help="dwarf: stars lighter than this [Msun]")
    ap.add_argument("--host-split", type=float, default=None, help="host mass classes split [Msun]")
    ap.add_argument("--dt", type=float, default=0.1, help="orbit step [Myr]")
    ap.add_argument("--soft", type=float, default=0.0,
                    help="force softening of the simulation near the dwarf [kpc] ~ finest cell size boxlen/2^levelmax; "
                         "encounters closer than this are smoothed (lowers lnLambda and the heating; 0 = unsoftened worst case)")
    ap.add_argument("--profile", action="store_true", help="print the host's density, mean particle mass and m*rho at fixed radii and exit")
    args = ap.parse_args()

    hd, dd = load(args.host), load(args.dwarf)
    host = Host(hd, class_split=args.host_split)
    if args.profile:
        print_profile(host)
        return
    groups, ddesc = dwarf_groups(dd, args.split_mass)

    print("HOST : %d particles, M = %.3e Msun, r_max = %.0f kpc; mass classes (%s):" % (len(hd), host.total, host.rmax, host.class_desc))
    for c in range(host.ncls):
        print("        class %d: mean particle mass %.3e Msun, total mass %.3e Msun" % (c, host.mean_mass_per_class[c], host.mass_per_class[c]))
    print("DWARF: %d particles (%s)" % (len(dd), ddesc))
    for g in groups:
        print("        %-13s N=%-7d m_p=%.3e Msun  M=%.3e  r_h=%.3f kpc  <v^2>^(1/2) inside r_h = %.1f km/s (3D)"
              % (g["name"], g["n"], g["mp"], g["mtot"], g["rh"], np.sqrt(g["s2"])))
    print("\nORBIT: R0 = %g kpc, e = %g, %s gravity, T = %g Myr, step %g Myr" % (args.R0, args.ecc, "MOND" if args.mond else "Newtonian", args.tmax, args.dt))
    res = integrate(host, groups, args.R0, args.ecc, args.tmax, args.mond, dt_myr=args.dt, soft=args.soft)
    print("       v_c(R0) = %.1f km/s; r from %.1f to %.1f kpc; time inside the host's extent: %.0f Myr; "
          "angular momentum conserved to %.2g" % (res["vc"], res["rmin"], res["rmax"], res["t_inside"], res["dL"]))

    print("\nCumulative heating in % of the dwarf component's <v^2> (= fractional energy gain ~ fractional radius growth):")
    hdr = "   t[Myr]    r[kpc]  v[km/s]  " + "  ".join("%-13s" % g["name"] for g in groups)
    print(hdr)
    for t, r, sp, h in res["rows"]:
        print("  %7.0f  %8.1f  %7.1f  " % (t, r, sp) + "  ".join("%11.3f%% " % (100.0 * h[gi] / g["s2"]) for gi, g in enumerate(groups)))

    print("\nSummary at the end of the orbit")
    for gi, g in enumerate(groups):
        tot = res["heat"][gi].sum()
        f = tot / g["s2"]
        print("  %-13s: d<v^2> = %.3g (km/s)^2 = %.1f%% of <v^2>   -> %s" % (g["name"], tot, 100 * f, verdict(f)))
        if host.ncls > 1 and tot > 0:
            parts = ", ".join("host class %d (m~%.2g Msun): %.0f%%" % (c, host.mean_mass_per_class[c], 100 * res["heat"][gi][c] / tot)
                              for c in range(host.ncls))
            print("                 share by host particle class: " + parts)
    print("\nHow to read it: the heating is proportional to the host particle mass (at fixed host density), so halving the "
          "host halo particle mass halves the numbers above. <5%: negligible; 5-20%: noticeable, check convergence "
          "(rerun with lighter host particles); >20%: the dwarf's size/profile will partly be set by numerical heating.")
    print("Caveats: static spherical host (no dynamical friction, no host response), impulse approximation, "
          "b_max = r_h of each component; accurate to a factor of a few.")


if __name__ == "__main__":
    main()
