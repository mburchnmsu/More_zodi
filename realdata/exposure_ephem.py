"""Week 15 task 6 / full-sky full model: per-exposure geometry at each exposure's mid-time (ecliptic J2000, astropy builtin
ephemeris) for the onboarding registry vectors:
  S⃗ = Earth barycentric position (AU; SPHEREx ≈ Earth, the 5×10⁻⁵ AU low-Earth-orbit offset is ignored), v⃗_E = Earth's
  velocity (AU/d), Ĵ = unit vector Sun → Jupiter (Nov 29), M̂ = unit vector Earth's centre → Moon (Nov 29; from SPHEREx
  it differs by < 1°, since the Moon is ~60 Earth radii away and SPHEREx ~1.1).
    C:\\JuliaDEPOT\\conda\\3\\x86_64\\envs\\zodipy\\python.exe -I realdata/exposure_ephem.py \
        data/tt_diffmed_sum/tt_diffmed_exposures.csv data/tt_change_ephem.csv
Input: a CSV with imageid, t_beg, t_end (MJD). Output: imageid, t_mid, Sx, Sy, Sz, vx, vy, vz, Jx, Jy, Jz, Mx, My, Mz."""
import sys
import numpy as np
from astropy.time import Time
from astropy.coordinates import get_body_barycentric_posvel, get_body_barycentric, solar_system_ephemeris

src, dst = sys.argv[1], sys.argv[2]
h = open(src).readline().strip().split(",")
A = np.genfromtxt(src, delimiter=",", skip_header=1, usecols=(h.index("imageid"), h.index("t_beg"), h.index("t_end")),
                  dtype=[("id", "i8"), ("tb", "f8"), ("te", "f8")])
tm = 0.5 * (A["tb"] + A["te"])
T = Time(tm, format="mjd", scale="utc")
with solar_system_ephemeris.set("builtin"):
    p, v = get_body_barycentric_posvel("earth", T)
    sun, jup, moon = (get_body_barycentric(b, T) for b in ("sun", "jupiter", "moon"))
eps = np.deg2rad(23.4392911)                          # ICRS (equatorial) → ecliptic J2000: rotate about x by −ε
def ecl(xyz):
    x, y, z = xyz
    return np.vstack([x, y * np.cos(eps) + z * np.sin(eps), -y * np.sin(eps) + z * np.cos(eps)])
unit = lambda a: a / np.linalg.norm(a, axis=0)
P = ecl(p.xyz.to_value("AU")); V = ecl(v.xyz.to_value("AU/d"))
J = unit(ecl((jup - sun).xyz.to_value("AU"))); M = unit(ecl((moon - p).xyz.to_value("AU")))
with open(dst, "w") as f:
    f.write("imageid,t_mid,Sx,Sy,Sz,vx,vy,vz,Jx,Jy,Jz,Mx,My,Mz\n")
    for i in range(len(tm)):
        f.write(f"{A['id'][i]},{tm[i]:.7f},{P[0,i]:.9f},{P[1,i]:.9f},{P[2,i]:.9f},{V[0,i]:.9e},{V[1,i]:.9e},{V[2,i]:.9e},"
                f"{J[0,i]:.7f},{J[1,i]:.7f},{J[2,i]:.7f},{M[0,i]:.7f},{M[1,i]:.7f},{M[2,i]:.7f}\n")
el = lambda U: np.rad2deg(np.arctan2(U[1], U[0])) % 360
print(f"{len(tm)} exposures, |S| {np.linalg.norm(P, axis=0).min():.4f}-{np.linalg.norm(P, axis=0).max():.4f} AU; "
      f"Jupiter ecl. lon {el(J).min():.1f}-{el(J).max():.1f} deg, max |Mz| {np.abs(M[2]).max():.3f} -> {dst}")
