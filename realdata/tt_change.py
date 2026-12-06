"""Week 15 task 6 (redefined Nov 22): the CHANGE of the sky over time, per exposure × level-9 cell (6.9′), sky-wide, from
the full tall table on Colibrí (read only: /fs1/project/18-interstellar/data/talltable). No absolute level is borrowed:
the network is trained on these changes only (sweeps/train_change.jl). One partition at a time:
  1. pixels at 4.9–5.1 μm with flags == 0 (stars and every other flagged pixel masked)
  2. scale each pixel to 5.0 μm with one fixed power law, f5 = flux × (5.0/λ)^ALPHA (no λ input to the network, user's
     choice; ALPHA = 6.1 is the within-exposure slope of the masked flux on the 192 local patches, see choices log)
  3. c = f5 − the pixel's (HEALPix level 15, 6.4″) median of f5 over time (cells with ≥ MIN_N visits): the static sky
     (stars below the mask, galaxies, CIB, DGL) and the time-average zodi cancel, the change remains
  4. per (exposure, level-9 cell): 3σ clip of c with σ = 1.4826 × MAD about the median, then the median of the kept pixels
  The same is done for SPHEREx's ZODI (scaled the same way), for the baseline only: cz = its change on the kept pixels.
Output: one parquet per partition in OUT (default data/tt_change): partition, imageid, cell9, n_pix, n_kept, c, cz,
f5 (median scaled flux), z5 (median scaled ZODI, for % only), lam (median λ, for diagnostics).
    $TALLTABLE_PYTHON -u realdata/tt_change.py TASK NTASKS        (partitions parts[TASK-1 :: NTASKS] of parts.txt)
    TTC_PARTS=id1:id2:... (only these partitions); TTC_ALPHA, TTC_OUT, TTD_MEM as in tt_diffmed.py
Stricter star mask (TTC_STARMASK=1; Dec 6, the user, for the 2.5 μm band where flags == 0 alone left the network behind
ZODI). Step 1 already drops MP_SOURCE pixels, but not the faint PSF wings around them nor stars below the flag threshold,
and those change between visits as the pixel grid lands differently on the star. On top of step 1:
  a. source footprint grown by about one pixel: drop every level-14 cell (12.9″, 2×2 SPHEREx pixels) whose samples have
     MP_SOURCE (bit 21) set in ≥ TTC_SRC_FRAC (0.10) of them (pixels with only MP_SOURCE set are read for this count only)
  b. faint unflagged sources: drop every level-15 cell whose time-median flux fref lies more than TTC_BRIGHT_K (5) robust
     σ (1.4826 MAD) above the median fref of its level-9 cell; smooth zodi and DGL vary little across 6.9′, a star does not
Extra output column n_pix0: flags == 0 pixels of the (exposure, cell) before a and b, so the masked fraction is kept.
"""
import os, sys, time
from pathlib import Path
import duckdb

DB = Path(os.environ.get("TALLTABLE_DB_DIR", "/fs1/project/18-interstellar/data/talltable"))
OUT = Path(os.environ.get("TTC_OUT", Path(__file__).resolve().parent.parent / "data" / "tt_change")); OUT.mkdir(parents=True, exist_ok=True)
LAM_LO, LAM_HI, MIN_N, LEVEL = float(os.environ.get("TTC_LAM_LO", "4.9")), float(os.environ.get("TTC_LAM_HI", "5.1")), 5, 15
LREF = float(os.environ.get("TTC_LREF", "5.0"))     # reference wavelength the flux is scaled to (Dec 1: 2.5 μm band, 2.45–2.55)
CELL = int(os.environ.get("TTC_CELL", "9"))     # cell level (9 = 6.9', 8 = 13.7'; Nov 29 step 2); column keeps the name cell9
ALPHA = float(os.environ.get("TTC_ALPHA", "6.1"))
if os.environ.get("TTC_ALPHA_FILE"):                # measured by realdata/tt_alpha.py (Dec 1, 2.5 μm)
    ALPHA = float(open(os.environ["TTC_ALPHA_FILE"]).read().split()[0])
SHIFT, SHIFT9 = 2 * (22 - LEVEL), 2 * (22 - CELL)                    # hphigh is HEALPix level 22, nested
STAR = os.environ.get("TTC_STARMASK", "0") == "1"
SRC, SHIFT14 = 1 << 21, 2 * (22 - 14)                                 # MP_SOURCE bit (realdata/talltable_flags.py)
SRC_FRAC, BRIGHT_K = float(os.environ.get("TTC_SRC_FRAC", "0.10")), float(os.environ.get("TTC_BRIGHT_K", "5"))
task, ntask = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) >= 3 else (1, 1)
if os.environ.get("TTC_PARTS"):
    parts = os.environ["TTC_PARTS"].replace(":", ",").split(",")
else:
    parts = [l.strip() for l in open(DB / "parts.txt") if l.strip()]
def order_pix(p):
    """Partition id = 4·4^k + ipix, with the pixel at HEALPix order k − 3 (orders 6–9)."""
    p, k = int(p), 0
    while 4 * 4 ** (k + 1) <= p:
        k += 1
    return k - 3, p - 4 * 4 ** k
# partitions finer than the cell level are processed together with the others in the same cell (one level-CELL cell then
# gets one median over all its pixels); at CELL = 9 every group is one partition, as before
groups = {}
for p in parts:
    o, ip = order_pix(p)
    key = (CELL, ip >> (2 * (o - CELL))) if o > CELL else (o, ip)
    groups.setdefault(key, []).append(p)
groups = list(groups.values())
if not os.environ.get("TTC_PARTS"):
    groups = groups[task - 1::ntask]
def connect():
    c = duckdb.connect()
    c.execute(f"SET threads TO {os.environ.get('SLURM_CPUS_PER_TASK', '4')}")
    c.execute(f"SET memory_limit = '{os.environ.get('TTD_MEM', '10GB')}'"); c.execute("SET preserve_insertion_order = false")
    c.execute(f"SET temp_directory = '{os.environ.get('TMPDIR', '/tmp')}/ttc_{os.getpid()}'")
    c.execute(f"CREATE TEMP TABLE w AS SELECT waveid, wavelength, pow({LREF} / wavelength, {ALPHA}) AS k "
              f"FROM read_parquet('{DB / 'waves.parquet'}') WHERE wavelength BETWEEN {LAM_LO} AND {LAM_HI}")
    return c
con = connect()
print(f"task {task}/{ntask}: {len(groups)} groups ({sum(map(len, groups))} partitions), cell level {CELL}, α = {ALPHA}" +
      (f", star mask: level-14 SOURCE fraction ≥ {SRC_FRAC}, level-15 fref > {BRIGHT_K} robust σ" if STAR else ""), flush=True)
t_all = time.time(); nd = 0
for g in groups:
    p = min(g, key=int)
    out = OUT / f"part={p}.parquet"
    if out.exists():
        continue
    if nd and nd % 200 == 0:
        con.close(); con = connect()
    fs = [DB / "pixels" / f"part={q}" / "compacted.parquet" for q in g]; f = fs[0]
    t0 = time.time()
    if STAR:
        head = f"""
    WITH raw AS (SELECT imageid, hphigh >> {SHIFT14} AS c14, hphigh >> {SHIFT} AS c15, hphigh >> {SHIFT9} AS cell9,
                        flux * w.k AS f5, zodi * w.k AS z5, w.wavelength AS lam, flags = {SRC} AS src
                 FROM read_parquet({[str(x) for x in fs]}) JOIN w USING (waveid)
                 WHERE (flags = 0 OR flags = {SRC}) AND isfinite(flux) AND isfinite(zodi)),
         n0 AS (SELECT imageid, cell9, count(*) AS n_pix0 FROM raw WHERE NOT src GROUP BY imageid, cell9),
         s14 AS (SELECT c14 FROM raw GROUP BY c14 HAVING avg(src::INT) >= {SRC_FRAC}),
         px AS (SELECT imageid, c15, cell9, f5, z5, lam FROM raw ANTI JOIN s14 USING (c14) WHERE NOT src),
         r0 AS (SELECT c15, any_value(cell9) AS cell9, median(f5) AS fref, median(z5) AS zref FROM px GROUP BY c15 HAVING count(*) >= {MIN_N}),
         b1 AS (SELECT cell9, median(fref) AS mb FROM r0 GROUP BY cell9),
         b2 AS (SELECT cell9, mb, median(abs(fref - mb)) AS madb FROM r0 JOIN b1 USING (cell9) GROUP BY cell9, mb),
         ref AS (SELECT c15, fref, zref FROM r0 JOIN b2 USING (cell9) WHERE fref <= mb + {BRIGHT_K} * 1.4826 * madb),"""
    else:
        head = f"""
    WITH px AS (SELECT imageid, hphigh >> {SHIFT} AS c15, hphigh >> {SHIFT9} AS cell9, flux * w.k AS f5, zodi * w.k AS z5,
                       w.wavelength AS lam
                FROM read_parquet({[str(x) for x in fs]}) JOIN w USING (waveid) WHERE flags = 0 AND isfinite(flux) AND isfinite(zodi)),
         ref AS (SELECT c15, median(f5) AS fref, median(z5) AS zref FROM px GROUP BY c15 HAVING count(*) >= {MIN_N}),"""
    sql = head + f"""
         d AS (SELECT imageid, cell9, f5, z5, lam, f5 - fref AS c, z5 - zref AS cz FROM px JOIN ref USING (c15)),
         m1 AS (SELECT imageid, cell9, median(c) AS m FROM d GROUP BY imageid, cell9),
         m2 AS (SELECT imageid, cell9, m, median(abs(c - m)) AS mad FROM d JOIN m1 USING (imageid, cell9) GROUP BY imageid, cell9, m),
         k AS (SELECT d.*, abs(c - m) <= 3 * 1.4826 * mad AS keep FROM d JOIN m2 USING (imageid, cell9))
    SELECT {p}::BIGINT AS partition, imageid, cell9, count(*)::INT AS n_pix, count(*) FILTER (WHERE keep)::INT AS n_kept,
           median(c) FILTER (WHERE keep)::FLOAT AS c, median(cz) FILTER (WHERE keep)::FLOAT AS cz,
           median(f5)::FLOAT AS f5, median(z5)::FLOAT AS z5, median(lam)::FLOAT AS lam
    FROM k GROUP BY imageid, cell9 HAVING count(*) >= 20"""
    if STAR:                    # n_pix0 (pixels before the extra mask) is joined on after aggregation
        i =sql.rindex("\n    SELECT "); body, agg = sql[:i], sql[i:]
        sql = body + ",\n    agg AS (" + agg + ")\n    SELECT agg.*, n0.n_pix0::INT AS n_pix0 FROM agg JOIN n0 USING (imageid, cell9) ORDER BY imageid, cell9"
    else:
        sql += " ORDER BY imageid, cell9"
    tmp = OUT / f".part={p}.parquet.tmp"
    try:
        con.execute(f"COPY ({sql}) TO '{tmp}' (FORMAT parquet)"); tmp.rename(out)
    except duckdb.Error as e:
        print(f"part={p}: FAILED {type(e).__name__}: {e}", flush=True); nd += 1; continue
    n = con.execute(f"SELECT count(*), coalesce(sum(n_kept), 0), " + ("coalesce(sum(n_pix) / nullif(sum(n_pix0), 0), 0)" if STAR else "1")
                    + f" FROM read_parquet('{out}')").fetchone(); nd += 1
    print(f"part={p}: {n[0]} rows, {n[1]} pixels kept" + (f" ({n[2]:.1%} of flags == 0 pixels pass the star mask)" if STAR else "") + ", "
          f"{sum(x.stat().st_size for x in fs) / 1e9:.2f} GB read from {len(fs)} partition(s) in {time.time() - t0:.1f} s", flush=True)
print(f"done: {nd} partitions in {time.time() - t_all:.0f} s", flush=True)
