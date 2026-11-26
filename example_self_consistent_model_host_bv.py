#!/usr/bin/python
"""
Host = halo from AGAMA's Milky Way example (Binney&Vasiliev 2023 DoublePowerLaw DF) + two exponential discs
(QuasiIsothermal DFs).  All three components are DF-based and iterated together.
Output text table  x y z vx vy vz m  (order: halo, disc1, disc2).
 
Usage:  python3 example_self_consistent_model_host_bv.py ../data/SCM_host_bv.ini [out.txt]
"""
import agama, numpy, sys, os, warnings
from configparser import RawConfigParser
 
# --- halo DF, copied from example_self_consistent_model_mw.py (needs scipy for Jcore) ---
def createNewDoublePowerLawDF(**params):
    def df(J):
        modJphi = abs(J[:,2])
        L = J[:,1] + modJphi
        c = L / (L + J[:,0])
        jt = (1.5 * J[:,0] + L) / L0
        jta = jt**alpha
        xi = jta / (1+jta)
        rat = (1-xi) * Fin + xi * Fout
        a = 0.5 * (rat+1)
        b = 0.5 * (rat-1)
        cL = numpy.where(L>0, J[:,1] * (a + b * modJphi / L) + modJphi, 0)
        fac = numpy.exp(beta * numpy.sin(numpy.pi/2 * c))
        hJ = J[:,0] / fac + 0.5 * (1 + c * xi) * fac * cL
        gJ = hJ
        result = norm / (2*numpy.pi * J0)**3 * (1 + J0/hJ)**slopeIn * (1 + gJ/J0)**(-slopeOut)
        if Jcutoff > 0:
            result *= numpy.exp(-(gJ / Jcutoff)**cutoffStrength)
        if Jcore > 0:
            result *= (1 + Jcore/hJ * (Jcore/hJ - zeta))**(-0.5*slopeIn)
        if rotFrac != 0:
            result *= 1 + rotFrac * numpy.tanh(J[:,2] / Jphi0)
        return result
    J0, L0, slopeIn, slopeOut, rotFrac, Jphi0, alpha, beta, Fin, Fout, Jcutoff, cutoffStrength, Jcore = (
        float(params[name]) for name in 
        ('J0', 'L0', 'slopeIn', 'slopeOut', 'rotFrac', 'Jphi0', 'alpha', 'beta',
        'Fin', 'Fout', 'Jcutoff', 'cutoffStrength', 'Jcore'))
    if Jcore > 0:
        import scipy.optimize, scipy.integrate
        def rootFnc(zeta):
            def integrand(t):
                hJ = Jcore * t*t*(3-2*t) / (1-t)**2 / (1+2*t)
                dhJdt = Jcore * 6*t / (1-t)**3 / (1+2*t)**2
                return (hJ**2 * dhJdt * (1 + J0/hJ)**slopeIn * (1+hJ/J0)**(-slopeOut) *
                    ((1 + Jcore/hJ * (Jcore/hJ-zeta))**(-0.5*slopeIn) - 1))
            return scipy.integrate.fixed_quad(integrand, 0.0, 1.0, n=20)[0]
        zeta = scipy.optimize.brentq(rootFnc, 0.0, 2.0)
    norm = 1.0
    norm = float(params['mass']) / agama.DistributionFunction(df).totalMass()
    print("Created a %s DF with mass %s" % (params['type'], params['mass']))
    return df
 
 
if __name__ == "__main__":
    iniFileName = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.realpath(sys.argv[0])) + "/../data/SCM_host_bv.ini"
    outName = sys.argv[2] if len(sys.argv) > 2 else "host_agama_bv.txt"
    ini = RawConfigParser()
    ini.optionxform = str
    ini.read(iniFileName)
    iniDFDarkHalo = dict(ini.items("DF dark halo"))
    iniDFdisk1    = dict(ini.items("DF disk 1"))
    iniDFdisk2    = dict(ini.items("DF disk 2"))
    iniSCMDisk    = dict(ini.items("SelfConsistentModel disk"))
    iniSCMHalo    = dict(ini.items("SelfConsistentModel halo"))
    iniSCM        = dict(ini.items("SelfConsistentModel"))
    nIter     = ini.getint("Run", "iterations")
    massDisc  = ini.getfloat("Run", "massDisc")
    massHalo  = ini.getfloat("Run", "massHalo")
 
    agama.setUnits(length=1, velocity=1, mass=1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
 
    model = agama.SelfConsistentModel(**iniSCM)
    model.potential = agama.Potential(iniFileName)      # initial guess: discs + halo
    dfHalo  = createNewDoublePowerLawDF(**iniDFDarkHalo)
    dfDisk1 = agama.DistributionFunction(potential=model.potential, **iniDFdisk1)
    dfDisk2 = agama.DistributionFunction(potential=model.potential, **iniDFdisk2)
 
    model.components = [
        agama.Component(df=dfDisk1, disklike=True,  **iniSCMDisk),
        agama.Component(df=dfDisk2, disklike=True,  **iniSCMDisk),
        agama.Component(df=dfHalo,  disklike=False, **iniSCMHalo),
    ]
    # user-defined Python DFs do not parallelise well (GIL): limit threads as in the example
    numThreads = (0 if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()
                  else min(agama.setNumThreads(0).prevNumThreads, 4))
    with agama.setNumThreads(numThreads):
        for it in range(1, nIter + 1):
            print("iteration %d" % it); sys.stdout.flush()
            model.iterate()
            print("  masses: disc1 %.4g disc2 %.4g halo %.4g Msun" %
                  tuple(c.density.totalMass() for c in model.components))
            r = numpy.array([10., 50., 100., 204.4, 350.])
            xyz = numpy.column_stack((r, r*0, r*0))
            vc = (-model.potential.force(xyz)[:, 0] * r)**0.5
            print("  vc at 10/50/100/204/350 kpc: " + " ".join("%.0f" % v for v in vc))
    model.potential.export("host_potential_bv.ini")
 
    rows = []
    comps = [(dfHalo, float(iniDFDarkHalo["mass"]), massHalo),
             (dfDisk1, 2*numpy.pi*float(iniDFdisk1['Sigma0'])*float(iniDFdisk1['Rdisk'])**2, massDisc),   # TARGET disc masses
             (dfDisk2, 2*numpy.pi*float(iniDFdisk2['Sigma0'])*float(iniDFdisk2['Rdisk'])**2, massDisc)]
    for kind, (df, mass, mp) in enumerate(comps):
        n = int(round(mass / mp))
        print("sampling kind %d: N=%d" % (kind, n)); sys.stdout.flush()
        xv, m = agama.GalaxyModel(model.potential, df, model.af).sample(n)
        m = numpy.full(n, mass / n)   # equal masses, total = target mass
        rows.append(numpy.column_stack([xv, m, numpy.full(n, kind)]))
    tab = numpy.vstack(rows)
    numpy.savetxt(outName, tab[:, :7], fmt="%.6e,%.6e,%.6e,%.5e,%.5e,%.5e,%.6e", delimiter=",")
    print("written %s; counts halo,disc1,disc2 = %s" % (outName, ",".join(str(int((tab[:, 7] == k).sum())) for k in range(3))))
    print("RAMSES boxlen must be > %.0f kpc" % (2 * numpy.abs(tab[:, :3]).max()))