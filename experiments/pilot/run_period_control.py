"""Reviewer control: does the ellipse's held-out error come from its period?

The Keplerian row of Table 2 takes the mean motion from the semi-major axis
through Kepler's third law, and declination alone determines the semi-major
axis poorly (it correlates with the mean anomaly at 0.98). This script refits
three models on the same training epochs, under the same Huber loss (5 arcmin)
and the same restart schedule, and scores them with the same epoch bootstrap
as Table 2:

* ellipse, period from a: the Table 2 row (six elements, third law);
* ellipse, period fixed: the same six elements, with the mean motion fixed to
  the sidereal period of 686.98 days, so that a only sets the scale;
* equant, period fixed: an eccentric circle with a separate equant point on
  the apsidal line and uniform angular motion about the equant at the
  sidereal period, with the inclination and node free (seven parameters:
  radius, centre offset, equant offset, longitude of aphelion, inclination,
  node, angle at the reference epoch). The geometry follows the reference
  implementation in the paper's figure script (equant_pos, equant_dec); light
  time is included here as it is in the ellipse, and the variant without it
  is reported as a check.

Restarts: one prior-knowledge start (the modern elements, or for the equant
the circle derived from them) plus 60 seeded random starts (seed 7), the
schedule of the Table 2 ellipse.

Usage: python experiments/pilot/run_period_control.py
Writes period_control.json and period_control.md beside this file.
"""

import json
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ephem as E  # noqa: E402
import models  # noqa: E402
import pilot_data as data  # noqa: E402
import run_pilot as RP  # noqa: E402

P_SID = 686.98
N_FIXED = 2.0 * np.pi / P_SID
F_SCALE = RP.F_SCALE
SEED = RP.SEED_KEPLER_HUBER
N_RANDOM = 60
OUT_JSON = os.path.join(HERE, "period_control.json")
OUT_MD = os.path.join(HERE, "period_control.md")


# ------------------------------------------------------------- ellipse, fixed n
def _ellipse_fixed_resid(theta, jd, dec_obs, jd_ref):
    a, e, inc, node, argp, M0 = theta
    pred = E.predicted_declination(jd, a, e, inc, node, argp, M0, jd_ref, n=N_FIXED)
    return (dec_obs - pred) / E.ARCMIN


def fit_ellipse_fixed(jd, dec_obs, jd_ref):
    """The starts and bounds of models.fit_kepler, with the mean motion fixed."""
    rng = np.random.default_rng(SEED)
    el = E.mars_modern_elements(jd_ref)
    starts = [[el["a"], el["e"], el["inc"], el["node"], el["argp"], el["M0"]]]
    for _ in range(N_RANDOM):
        starts.append([rng.uniform(1.2, 2.0), rng.uniform(0.0, 0.30),
                       rng.uniform(0.0, 0.15), rng.uniform(-np.pi, np.pi),
                       rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi)])
    lo, hi = models.KEP_LO, models.KEP_HI
    return _multistart(_ellipse_fixed_resid, starts, lo, hi, (jd, dec_obs, jd_ref))


# --------------------------------------------------------------------- equant
def equant_pos(j, a, ec, eq, varpi, inc, node, M0, jd_ref):
    """Heliocentric position, equatorial J2000, of the equant model (reference geometry)."""
    th = M0 + N_FIXED * (np.asarray(j, float) - jd_ref)   # uniform angle about the equant
    # apsidal frame: aphelion along +x, Sun at the origin, circle centre at
    # (ec a, 0), equant at (eq a, 0)
    c, q = ec * a, eq * a
    ux, uy = np.cos(th), np.sin(th)
    bx = q - c                       # ray from the equant: p = (q, 0) + s u, |p - (c, 0)| = a
    b = bx * ux
    s = -b + np.sqrt(np.maximum(b * b - (bx * bx - a * a), 0))
    x, y = q + s * ux, s * uy
    w = varpi - node                 # argument of aphelion in the orbit plane
    cw, sw, ci, si, cO, sO = np.cos(w), np.sin(w), np.cos(inc), np.sin(inc), np.cos(node), np.sin(node)
    x1, y1 = cw * x - sw * y, sw * x + cw * y
    x2, y2, z2 = x1, ci * y1, si * y1
    ecl = np.stack([cO * x2 - sO * y2, sO * x2 + cO * y2, z2], -1)
    return E._rotx(ecl, E.EPS_J2000)


def equant_dec(j, p, jd_ref, light_time=True):
    j = np.asarray(j, float)
    earth = E.earth_heliocentric_eq_j2000(j)
    geo = equant_pos(j, *p, jd_ref) - earth
    if light_time:
        for _ in range(2):
            delta = np.linalg.norm(geo, axis=-1)
            geo = equant_pos(j - delta / E.C_AU_PER_DAY, *p, jd_ref) - earth
    T = (j - 2451545.0) / 36525.0
    g = np.einsum("nij,nj->ni", E.precession_matrix(T), geo)
    return np.arcsin(g[..., 2] / np.linalg.norm(g, axis=-1))


EQ_LO = np.array([1.3, -0.3, -0.3, -10.0, 0.0, -10.0, -20.0])
EQ_HI = np.array([1.8, 0.3, 0.3, 10.0, 0.1, 10.0, 20.0])


def _equant_resid(p, jd, dec_obs, jd_ref, light_time):
    return (dec_obs - equant_dec(jd, p, jd_ref, light_time)) / E.ARCMIN


def fit_equant(jd, dec_obs, jd_ref, light_time=True):
    rng = np.random.default_rng(SEED)
    el = E.mars_modern_elements(jd_ref)
    varpi_aphelion = el["node"] + el["argp"] + np.pi
    starts = [[1.52, 0.09, 0.09, varpi_aphelion, el["inc"], el["node"], el["M0"] + np.pi]]
    for _ in range(N_RANDOM):
        starts.append([rng.uniform(1.3, 1.8), rng.uniform(-0.2, 0.2),
                       rng.uniform(-0.2, 0.2), rng.uniform(-np.pi, np.pi),
                       rng.uniform(0.0, 0.1), rng.uniform(-np.pi, np.pi),
                       rng.uniform(-np.pi, np.pi)])
    return _multistart(_equant_resid, starts, EQ_LO, EQ_HI, (jd, dec_obs, jd_ref, light_time))


# ----------------------------------------------------------------- machinery
def _multistart(fun, starts, lo, hi, args):
    records = []
    for s in starts:
        s = np.clip(np.array(s, float), lo + 1e-9, hi - 1e-9)
        try:
            r = least_squares(fun, s, bounds=(lo, hi), method="trf", loss="huber",
                              f_scale=F_SCALE, args=args, xtol=1e-12, ftol=1e-12,
                              gtol=1e-12, max_nfev=4000)
        except Exception:
            continue
        if np.all(np.isfinite(r.x)):
            records.append(dict(x=r.x.copy(), cost=float(r.cost)))
    records.sort(key=lambda d: d["cost"])
    best = records[0]
    at_opt = sum(r["cost"] <= best["cost"] * 1.01 + 1e-12 for r in records)
    return dict(theta=best["x"], cost=best["cost"], n_starts=len(starts),
                n_converged=len(records), n_at_optimum=int(at_opt))


def _block(name, n_params, period_rule, ri, ro, fit, params):
    return dict(model=name, n_params=n_params, period=period_rule,
                in_sample=RP.stats(ri), held_out=RP.stats(ro),
                huber_cost=fit["cost"], restarts=dict(n=fit["n_starts"],
                n_converged=fit["n_converged"], n_at_optimum=fit["n_at_optimum"]),
                params=params)


def main():
    t0 = time.time()
    D = data.build(split_year=1594)
    jd, dec = D["jd"], D["dec"]
    tr, te = jd < D["split_jd"], jd >= D["split_jd"]
    jd_ref = float(np.median(jd[tr]))
    out = dict(n_train=int(tr.sum()), n_heldout=int(te.sum()), jd_ref=jd_ref,
               loss="huber", f_scale_arcmin=F_SCALE, sidereal_period_days=P_SID,
               bootstrap=dict(n=RP.BOOTSTRAP_N, seed=RP.BOOTSTRAP_SEED,
                              unit="epochs within each split"),
               restart_seed=SEED, models={})

    k6 = models.fit_kepler(jd[tr], dec[tr], jd_ref, n_restarts=N_RANDOM, seed=SEED,
                           loss="huber", f_scale=F_SCALE)
    ri = (dec[tr] - models.predict_kepler(jd[tr], k6)) / E.ARCMIN
    ro = (dec[te] - models.predict_kepler(jd[te], k6)) / E.ARCMIN
    rs = models.restart_summary(k6)
    a = float(k6["theta"][0])
    out["models"]["ellipse_period_from_a"] = _block(
        "Ellipse, period from a (Table 2 row)", 6, "third law from the fitted a",
        ri, ro, dict(cost=k6["cost"], n_starts=N_RANDOM + 1, n_converged=rs["n"],
                     n_at_optimum=rs["n_at_global"]),
        dict(zip(models.KEP_NAMES, map(float, k6["theta"])),
             implied_period_days=float(2 * np.pi / np.sqrt(E.GM_SUN / a ** 3))))
    print(f"[ellipse, period from a] {np.median(np.abs(ri)):.2f} / {np.median(np.abs(ro)):.2f}", flush=True)

    kf = fit_ellipse_fixed(jd[tr], dec[tr], jd_ref)
    th = kf["theta"]
    pf = lambda j: E.predicted_declination(j, *th, jd_ref, n=N_FIXED)  # noqa: E731
    ri = (dec[tr] - pf(jd[tr])) / E.ARCMIN
    ro = (dec[te] - pf(jd[te])) / E.ARCMIN
    out["models"]["ellipse_period_fixed"] = _block(
        "Ellipse, period fixed", 6, f"fixed at {P_SID} d", ri, ro, kf,
        dict(zip(models.KEP_NAMES, map(float, th))))
    print(f"[ellipse, period fixed] {np.median(np.abs(ri)):.2f} / {np.median(np.abs(ro)):.2f}", flush=True)

    for light_time, key, label in ((True, "equant_period_fixed", "Equant, period fixed"),
                                   (False, "equant_period_fixed_no_light_time",
                                    "Equant, period fixed, no light time (reference geometry as written)")):
        fe = fit_equant(jd[tr], dec[tr], jd_ref, light_time)
        p = fe["theta"]
        ri = (dec[tr] - equant_dec(jd[tr], p, jd_ref, light_time)) / E.ARCMIN
        ro = (dec[te] - equant_dec(jd[te], p, jd_ref, light_time)) / E.ARCMIN
        out["models"][key] = _block(
            label, 7, f"fixed at {P_SID} d", ri, ro, fe,
            dict(zip(["radius", "centre_offset", "equant_offset", "aphelion_longitude",
                      "inc", "node", "angle_at_jd_ref"], map(float, p))))
        print(f"[{label}] {np.median(np.abs(ri)):.2f} / {np.median(np.abs(ro)):.2f}", flush=True)

    out["runtime_seconds"] = round(time.time() - t0, 1)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    with open(OUT_MD, "w") as f:
        f.write(render(out))
    print(render(out))


def _cell(s):
    if s.get("medae") is None:
        return "n < 10"
    lo, hi = s["medae_ci95"]
    return f"{s['medae']:.2f} [{lo:.2f}, {hi:.2f}]"


def render(out):
    lines = [
        "# Period control: ellipse with fixed period and circle with equant",
        "",
        f"Median absolute residual in arcmin on Tycho's Mars declinations, {out['n_train']} training and "
        f"{out['n_heldout']} held-out epochs, with epoch-bootstrap 95 percent intervals "
        f"({out['bootstrap']['n']:,} resamples, seed {out['bootstrap']['seed']}). Every model is fitted "
        f"under the Huber loss at {out['f_scale_arcmin']:g} arcmin from one prior-knowledge start and "
        f"60 random starts (seed {out['restart_seed']}). Written by `run_period_control.py`.",
        "",
        "| Model | Parameters | Period | In sample (arcmin) | Held out (arcmin) | Starts at optimum |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for m in out["models"].values():
        r = m["restarts"]
        lines.append(f"| {m['model']} | {m['n_params']} | {m['period']} | {_cell(m['in_sample'])} | "
                     f"{_cell(m['held_out'])} | {r['n_at_optimum']}/{r['n']} |")
    k6 = out["models"]["ellipse_period_from_a"]["params"]
    lines += ["", f"The free ellipse implies a period of {k6['implied_period_days']:.2f} days "
              f"(a = {k6['a']:.5f} AU) against the sidereal {out['sidereal_period_days']} days.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
