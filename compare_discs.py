#!/usr/bin/env python3
"""
compare_discs.py -- compare the two stellar discs of two initial-condition files (e.g. DICE vs the two-disc galstep).

Per disc and per code it measures, in cylindrical radial bins R (disc centre = mass centre of all disc particles):
   surface density Sigma(R), exponential scale length Rd (fit), mean |z| and rms z,
   <v_phi>, sigma_R, sigma_phi, sigma_z, sigma_z/sigma_R, and an approximate Toomre Q of the disc itself
   (Q = sigma_R * kappa / (3.36 G Sigma), kappa from the <v_phi>(R) curve -- a rough number, see the printout).

Inputs (either a text table x y z vx vy vz m [kpc, km/s, Msun; CSV or whitespace, header ok], or any file pynbody
can load, e.g. the galstep Gadget file; for those the masses are multiplied by --?-mass-scale, galstep: 1e10).

How the discs are found (per file):
   --a-counts H,D1,D2   file order: first H halo particles, then D1 (disc 1), then D2 (disc 2)   [galstep: halo, disc1, disc2]
   (default)            by particle mass: the heaviest mass level is the halo, the other two levels are the two discs.
                        This fails if both discs have the same particle mass -> then give --?-counts.
   --a-discs-only       the file contains only the two discs (no halo): split by --a-counts 0,D1,D2 or by mass.
The two discs of each file are labelled "inner"/"outer" by their median radius, so the order in the file doesn't matter.

Examples:
   python compare_discs.py dice_galaxy.txt galstep_full.dat --label-a DICE --label-b galstep \\
        --b-counts 2400000,754000,161400 --b-mass-scale 1e10
   python compare_discs.py dice_galaxy.txt galstep_table.txt --a-counts 100000,60000,40000
"""
import argparse

import numpy as np

G = 4.30091e-6  # kpc (km/s)^2 / Msun


# ---------------------------------------------------------------- input
def read_text(path):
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
    d = np.loadtxt(path, comments="#", delimiter=delim, skiprows=skip, ndmin=2)
    if d.shape[1] < 7:
        raise ValueError("need 7 columns")
    return d[:, :7]


def load_any(path, mass_scale):
    try:
        d = read_text(path)
        d[:, 6] *= mass_scale if mass_scale != 1.0 else 1.0
        return d
    except Exception:
        pass
    import pynbody
    s = pynbody.load(path)
    pos = np.asarray(s["pos"], float)
    vel = np.asarray(s["vel"], float)
    m = np.asarray(s["mass"], float) * mass_scale
    print(f"{path}: loaded with pynbody; units pos {s['pos'].units}, vel {s['vel'].units}, mass {s['mass'].units} "
          f"(raw numbers used, mass x {mass_scale:g})")
    return np.column_stack([pos, vel, m])


def split_discs(d, counts, name):
    if counts is not None:
        h, d1, d2 = counts
        if h + d1 + d2 > len(d):
            raise SystemExit(f"{name}: counts {counts} exceed the {len(d)} particles in the file")
        return d[h:h + d1], d[h + d1:h + d1 + d2]
    m = d[:, 6]
    lv = np.unique(np.round(np.log10(m), 3))
    if len(lv) < 3:
        raise SystemExit(f"{name}: found {len(lv)} particle-mass level(s); need halo + 2 disc levels. "
                         f"Give --{name[0].lower()}-counts H,D1,D2 (file order).")
    # heaviest mass level = halo, every other level must be one of the 2 discs
    halo = np.isclose(np.log10(m), lv[-1], atol=2e-3)
    rest = ~halo
    lv2 = np.unique(np.round(np.log10(m[rest]), 3))
    if len(lv2) != 2:
        raise SystemExit(f"{name}: after removing the heaviest level, {len(lv2)} mass levels remain (need 2). "
                         f"Give --{name[0].lower()}-counts H,D1,D2.")
    a = rest & np.isclose(np.log10(m), lv2[0], atol=2e-3)
    b = rest & np.isclose(np.log10(m), lv2[1], atol=2e-3)
    return d[a], d[b]


# ---------------------------------------------------------------- measurement
def measure(disc, centre, vbulk, edges, zmax, nmin=50):
    x = disc[:, :3] - centre
    v = disc[:, 3:6] - vbulk
    m = disc[:, 6]
    R = np.hypot(x[:, 0], x[:, 1]); z = x[:, 2]
    ph = np.arctan2(x[:, 1], x[:, 0])
    vR = v[:, 0] * np.cos(ph) + v[:, 1] * np.sin(ph)
    vp = -v[:, 0] * np.sin(ph) + v[:, 1] * np.cos(ph)
    if np.sum(m * vp) < 0:                         # make the rotation positive
        vp = -vp
    vz = v[:, 2]
    out = {k: np.full(len(edges) - 1, np.nan) for k in
           ["R", "N", "sigma_dens", "mabsz", "rmsz", "vphi", "sR", "sP", "sZ"]}
    for i in range(len(edges) - 1):
        s = (R >= edges[i]) & (R < edges[i + 1])
        if s.sum() < nmin:
            continue
        out["R"][i] = np.median(R[s]); out["N"][i] = s.sum()
        out["sigma_dens"][i] = m[s].sum() / (np.pi * (edges[i + 1] ** 2 - edges[i] ** 2))
        out["mabsz"][i] = np.mean(np.abs(z[s])); out["rmsz"][i] = np.sqrt(np.mean(z[s] ** 2))
        k = s & (np.abs(z) < zmax)
        if k.sum() >= nmin:
            out["vphi"][i] = np.mean(vp[k]); out["sR"][i] = np.std(vR[k])
            out["sP"][i] = np.std(vp[k]); out["sZ"][i] = np.std(vz[k])
    out["Rmed"] = np.median(R)
    out["mass"] = m.sum(); out["n"] = len(m)
    # Toomre Q (rough)
    Rb, vc = out["R"], out["vphi"]
    ok = np.isfinite(Rb) & np.isfinite(vc)
    Q = np.full_like(Rb, np.nan)
    if ok.sum() > 4:
        vs = np.convolve(vc[ok], np.ones(3) / 3, mode="same"); vs[0], vs[-1] = vc[ok][0], vc[ok][-1]
        dv = np.gradient(vs, Rb[ok])
        kap2 = 2 * vs / Rb[ok] * (dv + vs / Rb[ok])
        kap = np.sqrt(np.clip(kap2, 1e-9, None))
        Q[ok] = out["sR"][ok] * kap / (3.36 * G * out["sigma_dens"][ok])
    out["Q"] = Q
    # exponential scale length from a linear fit of ln Sigma
    Rd0 = out["Rmed"] / 1.678
    f = np.isfinite(out["sigma_dens"]) & (Rb > 0.5 * Rd0) & (Rb < 4 * Rd0)
    if f.sum() >= 3:
        p = np.polyfit(Rb[f], np.log(out["sigma_dens"][f]), 1)
        out["Rd"] = -1.0 / p[0] if p[0] < 0 else np.nan
    else:
        out["Rd"] = np.nan
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file_a"); ap.add_argument("file_b")
    ap.add_argument("--label-a", default="A"); ap.add_argument("--label-b", default="B")
    ap.add_argument("--a-counts", default=None, help="H,D1,D2 particle counts in file order")
    ap.add_argument("--b-counts", default=None)
    ap.add_argument("--a-mass-scale", type=float, default=1.0, help="factor to Msun (pynbody-loaded files; galstep: 1e10)")
    ap.add_argument("--b-mass-scale", type=float, default=1.0)
    ap.add_argument("--zmax", type=float, default=2.0, help="|z| limit [kpc] for the kinematics")
    ap.add_argument("--rmax", type=float, default=30.0)
    ap.add_argument("--out", default="compare_discs.png")
    args = ap.parse_args()

    files = []
    for path, lab, cnt, ms in [(args.file_a, args.label_a, args.a_counts, args.a_mass_scale),
                               (args.file_b, args.label_b, args.b_counts, args.b_mass_scale)]:
        d = load_any(path, ms)
        counts = tuple(int(c) for c in cnt.split(",")) if cnt else None
        d1, d2 = split_discs(d, counts, lab)
        allm = np.concatenate([d1[:, 6], d2[:, 6]])
        allx = np.vstack([d1[:, :3], d2[:, :3]]); allv = np.vstack([d1[:, 3:6], d2[:, 3:6]])
        centre = np.average(allx, axis=0, weights=allm)
        vb = np.average(allv, axis=0, weights=allm)
        edges = np.concatenate([np.arange(0, 5, 0.5), np.arange(5, args.rmax + 1e-9, 2.0)])
        res = [measure(dd, centre, vb, edges, args.zmax) for dd in (d1, d2)]
        res.sort(key=lambda r: r["Rmed"])         # inner disc first
        files.append((lab, res))

    # ---------------- printout
    names = ["inner", "outer"]
    for lab, res in files:
        for nm, r in zip(names, res):
            print(f"{lab:>10s} {nm:5s}: N={r['n']:8d}  M={r['mass']:.4e} Msun  median R={r['Rmed']:.2f}  Rd(fit)={r['Rd']:.2f} kpc")
    for k, nm in enumerate(names):
        a, b = files[0][1][k], files[1][1][k]
        print(f"\n{nm.upper()} disc:  {files[0][0]} vs {files[1][0]}   (kinematics for |z|<{args.zmax} kpc)")
        print("   R[kpc]  Sig_b/Sig_a   <|z|>_a  <|z|>_b   vphi_a  vphi_b   sR_a   sR_b   sPhi_a sPhi_b  sZ_a   sZ_b    Q_a   Q_b")
        for i in range(len(a["R"])):
            if np.isfinite(a["R"][i]) and np.isfinite(b["R"][i]) and i % 2 == 0:
                print(f"  {a['R'][i]:7.2f}  {b['sigma_dens'][i]/a['sigma_dens'][i]:9.3f}  {a['mabsz'][i]:7.3f} {b['mabsz'][i]:7.3f}"
                      f"  {a['vphi'][i]:7.1f} {b['vphi'][i]:7.1f}  {a['sR'][i]:6.1f} {b['sR'][i]:6.1f}  {a['sP'][i]:6.1f} {b['sP'][i]:6.1f}"
                      f"  {a['sZ'][i]:6.1f} {b['sZ'][i]:6.1f}  {a['Q'][i]:5.2f} {b['Q'][i]:5.2f}")

    # ---------------- figure
    import matplotlib
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
    cols = ["#1f77b4", "#d95f02"]
    styles = ["-", "--"]
    panels = [("sigma_dens", "Sigma(R) [Msun/kpc^2]", True), ("mabsz", "<|z|> [kpc]", False),
              ("vphi", "<v_phi> [km/s]", False), ("sR", "sigma_R [km/s]", False),
              ("sP", "sigma_phi [km/s]", False), ("sZ", "sigma_z [km/s]", False),
              ("ratio", "sigma_z / sigma_R", False), ("Q", "Toomre Q (approx.)", False)]
    for a_, (key, lab_y, logy) in zip(ax.ravel(), panels):
        for (lab, res), c in zip(files, cols):
            for nm, r, ls in zip(names, res, styles):
                y = r["sZ"] / r["sR"] if key == "ratio" else r[key]
                a_.plot(r["R"], y, ls, color=c, marker="o", ms=3, label=f"{lab} {nm}")
        a_.set_xlabel("R [kpc]"); a_.set_ylabel(lab_y)
        if logy:
            a_.set_yscale("log")
        a_.grid(alpha=0.25)
    ax[0, 0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(args.out, dpi=130)
    print("\nfigure written:", args.out)


if __name__ == "__main__":
    main()
