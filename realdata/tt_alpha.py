"""In-band power-law slope α for scaling the flux to a reference wavelength (Dec 1: the 2.5 μm band, 2.45–2.55 μm).
At 5 μm α = 6.1 came from the within-exposure slope of ln(masked flux) vs ln λ on 192 local patches (ZODI gave 6.11).
Here the same idea on every STRIDE-th partition of the full tall table (read only): within each (exposure, level-9 cell),
demean λ and the flags == 0 pixel values, then pool the slope over all groups:
  linear (primary; no positivity cut, so faint noisy pixels are not biased): b = Σ dλ·dF / Σ dλ², α = −b · λ̄ / F̄
  log (check; flux > 0 only): α = −Σ d lnλ · d lnF / Σ (d lnλ)²
for the flux and for SPHEREx's ZODI. Writes the linear flux α to OUT (first token), the rest as a comment.
    $TALLTABLE_PYTHON -u realdata/tt_alpha.py LAM_LO LAM_HI STRIDE OUT
"""
import os, sys, time
from pathlib import Path
import duckdb

DB = Path("/fs1/project/18-interstellar/data/talltable")
lo, hi, stride, out = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
parts = [l.strip() for l in open(DB / "parts.txt") if l.strip()][::stride]
con = duckdb.connect(); con.execute(f"SET threads TO {os.environ.get('SLURM_CPUS_PER_TASK', '4')}")
con.execute(f"SET memory_limit = '{os.environ.get('TTD_MEM', '14GB')}'")
con.execute(f"CREATE TEMP TABLE w AS SELECT waveid, wavelength AS l FROM read_parquet('{DB / 'waves.parquet'}') WHERE wavelength BETWEEN {lo} AND {hi}")
K = ["lf", "lz", "ll", "sf", "sz", "sl", "n", "Lf", "Lz", "LL"]; S = dict.fromkeys(K, 0.0); t0 = time.time()
def alphas():
    lb, fb, zb = S["sl"] / S["n"], S["sf"] / S["n"], S["sz"] / S["n"]
    return (-S["lf"] / S["ll"] * lb / fb, -S["lz"] / S["ll"] * lb / zb, -S["Lf"] / S["LL"], -S["Lz"] / S["LL"], fb, zb)
for i, p in enumerate(parts):
    f = DB / "pixels" / f"part={p}" / "compacted.parquet"
    r = con.execute(f"""
      WITH px AS (SELECT imageid, hphigh >> 26 AS c9, w.l, flux AS f, zodi AS z FROM read_parquet('{f}') JOIN w USING (waveid)
                  WHERE flags = 0 AND isfinite(flux) AND isfinite(zodi)),
           g AS (SELECT imageid, c9, avg(l) AS ml, avg(f) AS mf, avg(z) AS mz FROM px GROUP BY imageid, c9 HAVING count(*) >= 20),
           q AS (SELECT px.*, ml, mf, mz FROM px JOIN g USING (imageid, c9)),
           gl AS (SELECT imageid, c9, avg(ln(l)) AS a, avg(ln(f)) AS b, avg(ln(z)) AS c FROM q WHERE f > 0 AND z > 0 GROUP BY imageid, c9)
      SELECT sum((l - ml) * (f - mf)), sum((l - ml) * (z - mz)), sum((l - ml) * (l - ml)), sum(f), sum(z), sum(l), count(*),
             (SELECT sum((ln(l) - a) * (ln(f) - b)) FROM q JOIN gl USING (imageid, c9) WHERE f > 0 AND z > 0),
             (SELECT sum((ln(l) - a) * (ln(z) - c)) FROM q JOIN gl USING (imageid, c9) WHERE f > 0 AND z > 0),
             (SELECT sum((ln(l) - a) * (ln(l) - a)) FROM q JOIN gl USING (imageid, c9) WHERE f > 0 AND z > 0)
      FROM q""").fetchone()
    if r[6]:
        for k, v in zip(K, r): S[k] += v or 0.0
    if (i + 1) % 25 == 0 and S["n"] > 0:
        a = alphas(); print(f"{i + 1}/{len(parts)} partitions, {S['n']:,.0f} pixels: α linear flux {a[0]:.3f}, ZODI {a[1]:.3f}; log flux {a[2]:.3f}, ZODI {a[3]:.3f}; mean flux {a[4]:.4f}, ZODI {a[5]:.4f} MJy/sr ({time.time() - t0:.0f} s)", flush=True)
a = alphas()
print(f"DONE {lo}-{hi} μm: {len(parts)} partitions, {S['n']:,.0f} pixels: α linear flux {a[0]:.3f}, ZODI {a[1]:.3f}; log flux {a[2]:.3f}, ZODI {a[3]:.3f}; mean flux {a[4]:.4f}, ZODI {a[5]:.4f} MJy/sr", flush=True)
open(out, "w").write(f"{a[0]:.3f}  # linear flux; ZODI {a[1]:.3f}; log flux {a[2]:.3f}, ZODI {a[3]:.3f}; {lo}-{hi} um, stride {stride}, {S['n']:.0f} pixels\n")
