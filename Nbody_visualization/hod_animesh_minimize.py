"""Five-parameter HOD fit for a magnitude-threshold sample on subbox 42."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import local
import argparse
import os
from scipy.optimize import brentq, differential_evolution
from pathlib import Path
import json
from datetime import datetime, timezone
import numpy as np
import fitsio
import treecorr
from scipy.special import erf
from scipy.linalg import cho_factor, cho_solve
from astropy.cosmology import FlatLambdaCDM
import pickle
from colossus.halo import concentration
from colossus.cosmology import cosmology as ccosmo

ROOT = Path('/user/animesh.sah')
SEED = 17
N_RANDOM = 1_500_000
N_THREADS = int(os.environ.get("OMP_NUM_THREADS", 8))
observer = np.array([510., 510., 510.])
rotation = np.eye(3)
H0, OM0, OB0, SIGMA8, NS = 67.36, 0.315192, 0.02237 / 0.6736**2, 0.807952, 0.9649
cosmo = FlatLambdaCDM(H0=H0, Om0=OM0)
z_grid = np.linspace(0, 0.4, 4001)
chi_grid = cosmo.comoving_distance(z_grid).value * H0 / 100
ccosmo.setCosmology('abacus_c000', flat=True, H0=H0, Om0=OM0, Ob0=OB0, sigma8=SIGMA8, ns=NS)
def z_of_chi(r):
    return np.interp(r, chi_grid, z_grid)

def n_cen(logM, lgMmin, sigma):
    return 0.5 * (1 + erf((logM - lgMmin) / (np.sqrt(2) * sigma)))

def n_sat_given_cen(logM, lgM1, alpha=1.0, lgM0=-np.inf):
    # mean number of satellites in a halo that has a central
    M, M0, M1 = 10**logM, 10**lgM0, 10**lgM1
    return (np.clip(M - M0, 0, None) / M1)**alpha

def nfw_mu(x,c):  ##CDF of the NFW radial distribution F(r) = M(<r)/M(<Rvir) for a halo with concentration c, evaluated at r/Rvir = x
    return (np.log1p(c*x) - c*x / (1 + c*x))/(np.log1p(c)-c/(1+c))  # probability that satellite lies within radius r = x * Rvir (assuming NFW profile)

def random_directions(n, rng):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def place_satellites(sat,rng,conc,R200):
    c_sat= conc[sat]
    u = rng.uniform(size=len(sat)) #random number for each satellite
    lo = np.zeros(len(sat))
    hi = np.ones(len(sat))
    for _ in range(40):   #finds the condition where the CDF of the NFW profile is equal to the random number u, using bisection method
        mid = 0.5 * (lo + hi)
        below = nfw_mu(mid, c_sat) < u
        lo = np.where(below, mid, lo)      # update the lower bound
        hi = np.where(below, hi, mid)     # update the upper bound
    x = 0.5 * (lo + hi)
    r = x * R200[sat]
    return r



def populate_halos(halos,logM,lgMmin,sigma,lgM1,alpha,lgM0,seed,conc,R200m):
    rand_seed = np.random.default_rng(seed)
    pos_halo = halos['x_L2com'].astype(np.float32)
    central_exists = rand_seed.uniform(size=len(halos)) < n_cen(logM, lgMmin, sigma)
    mean_sat_given_cen = n_sat_given_cen(logM, lgM1, alpha, lgM0) 
    num_sat = rand_seed.poisson(mean_sat_given_cen) * central_exists
 
    sat = np.repeat(np.arange(len(halos)), num_sat)
    r_sat = place_satellites(sat, rand_seed, conc, R200m)

    pos_sat = pos_halo[sat] + r_sat[:,None]*random_directions(len(sat), rand_seed)
    pos_cen = pos_halo[central_exists]
    pos_gal = np.vstack((pos_cen, pos_sat))
    host_indices = np.concatenate((np.flatnonzero(central_exists), sat))
    return pos_gal, host_indices
        

def sky_from_positions(pos):
    rel = (pos - observer) @ rotation
    r = np.linalg.norm(rel, axis=1)
    ra = np.degrees(np.arctan2(rel[:,1], rel[:,0])) % 360
    dec = np.degrees(np.arcsin(np.clip(rel[:,2] / np.maximum(r, 1e-12), -1, 1)))
    return ra, dec, r

seed_state = local()


def seed_curve(seed, lgMmin_trial, sigma, lgM0, lgM1_trial, alpha):
    # TreeCorr caches fields on Catalog objects. Each worker owns its cache.
    if not hasattr(seed_state, "random_catalog"):
        seed_state.random_catalog = treecorr.Catalog(
            ra=ra_r, dec=dec_r, w=random_weights, ra_units="deg", dec_units="deg",
        )
    xyz, _ = populate_halos(
        sub42_halos, sub42_logM, lgMmin_trial, sigma, lgM1_trial,
        alpha, lgM0, seed, sub42_conc, sub42_radius,
    )
    ra_g, dec_g, dist_g = sky_from_positions(xyz - 500.0)
    selection_rng = np.random.default_rng(seed + 2000)
    selected = selection_rng.random(len(xyz)) < radial_keep_prob(dist_g)

    fit_gal = treecorr.Catalog(
        ra=ra_g[selected], dec=dec_g[selected],
        ra_units="deg", dec_units="deg",
    )
    dd = treecorr.NNCorrelation(**fit_config)
    dr = treecorr.NNCorrelation(**fit_config)
    dd.process(fit_gal, num_threads=N_THREADS)
    dr.process(fit_gal, seed_state.random_catalog, num_threads=N_THREADS)
    return dd.calculateXi(rr=fit_rr, dr=dr)[0].copy()


def score_hod(lgMmin_trial, sigma, lgM0, lgM1_trial, alpha, seeds):
    p_cen = n_cen(sub42_logM, lgMmin_trial, sigma)
    mean_sat = n_sat_given_cen(sub42_logM, lgM1_trial, alpha, lgM0)
    nbar_model = np.sum(p_cen * (1 + mean_sat)) / 500.0**3
    chi2_n = ((nbar_model - nbar_target) / (0.10 * nbar_target))**2

    run_seed = partial(seed_curve, lgMmin_trial=lgMmin_trial, sigma=sigma,
                       lgM0=lgM0, lgM1_trial=lgM1_trial, alpha=alpha)
    curves = list(seed_pool.map(run_seed, seeds))
    w_model = np.mean(curves, axis=0)
    d = (w_model - w)[fit_bins]
    chi2_w = float(d @ cho_solve(fit_cov, d))

    return dict(
        lgMmin=lgMmin_trial, lgM1=lgM1_trial, nbar=nbar_model,
        chi2_n=chi2_n, chi2_w=chi2_w, score=chi2_n + chi2_w,
        w_model=w_model,
    )
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Score only the pilot reference with two seeds.")
    parser.add_argument("--out", type=Path, help="New output directory.")
    parser.add_argument("--seed-workers", type=int, default=1,
                        help="Concurrent HOD seeds; each uses OMP_NUM_THREADS TreeCorr threads.")
    parser.add_argument("--mag-limit", type=float, default=-20.22)
    parser.add_argument("--maxiter", type=int,
                        help="differential_evolution generations; evaluations = (maxiter+1)*popsize*5.")
    parser.add_argument("--target-dir", type=Path, help="Directory holding clustering pickle and radial NPZ files.")
    args = parser.parse_args()
    if args.maxiter is None:
        smith_targets = ROOT / "hod_mocks/animesh_smith_thresholds"
        args.maxiter = 27 if args.target_dir == smith_targets else 12
    if args.maxiter < 0:
        parser.error("--maxiter must be nonnegative")
    print(f"Maximum search trials: {25 * (args.maxiter + 1)}", flush=True)
    if args.seed_workers < 1:
        parser.error("--seed-workers must be positive")
    print(f"{args.seed_workers} seed workers, {N_THREADS} TreeCorr threads per worker", flush=True)
    run_dir = args.out or ROOT / "hod_mocks" / "animesh_minimize" / f"Mr{args.mag_limit:.2f}" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    print("Output:", run_dir, flush=True)
    rho_m = OM0 * 2.775e11
    lgM_table = np.linspace(10.5, 15.6, 200)
    c_table = concentration.concentration(10**lgM_table, "200m", 0.1, model="diemer19")
    clustering_dir = args.target_dir or ROOT / "hod_mocks/mag_thresholds_v3"
    with (clustering_dir / "targets_binweights.pkl").open("rb") as target_file:
        targets = pickle.load(target_file)
    if args.mag_limit not in targets:
        parser.error(f"Missing clustering target for M_r < {args.mag_limit:.2f}")
    t = targets[args.mag_limit]['joint']
    theta, w, cov = t['theta'], t['xi'], t['cov']    # combined N+S, 12 bins

    # Provisional volume density used to normalize the v1 radial selection.
    density_dir = args.target_dir or ROOT / "hod_mocks/mag_thresholds/20261124T112240393393Z"
    density_path = density_dir / f"target_Mr{args.mag_limit:.2f}.npz"
    with np.load(density_path) as density_target:
        nbar_target = density_target['nbar'].item()

    with np.load(density_path) as target:
        true_z_grid = target["true_centers"]
        selection_prob = target["selection_prob"]

    def radial_keep_prob(distance):
        return np.interp(
            z_of_chi(distance), true_z_grid, selection_prob, left=0, right=0
        )

    rng = np.random.default_rng(SEED + 1000)
    random_xyz = rng.uniform(500., 1000., size=(N_RANDOM, 3))
    ra_r, dec_r, dist_r = sky_from_positions(random_xyz)

    random_weights = radial_keep_prob(dist_r)
    fit_rand = treecorr.Catalog(
        ra=ra_r, dec=dec_r, w=random_weights,
        ra_units="deg", dec_units="deg",
    )
    fit_config = {**targets["config"]["THETA_BINS"], "var_method": "shot"}
    fit_rr = treecorr.NNCorrelation(**fit_config)
    fit_rr.process(fit_rand, num_threads=N_THREADS)

    fit_bins = fit_rr.weight > 0
    fit_cov = cho_factor(cov[np.ix_(fit_bins, fit_bins)])

    # Use the subbox 42 geometry tested in the notebook.
    # Its cube is [1000, 1500]^3. Translating it by -500 along each axis
    # reproduces subbox 21's observer geometry, so fit_rand and fit_rr also apply.
    sub42_path = Path('/user/shadab/globus_data/cosmosim/NFW_Abacus'
                      '/AbacusSummit_base_c000_ph000/z0.100/sub_42_nsub_4.fits')
    sub42_halos = fitsio.read(
        sub42_path, columns=['x_L2com', 'Mabacus_clean']
    )
    sub42_halos = sub42_halos[sub42_halos['Mabacus_clean'] > 0]
    sub42_mass = sub42_halos['Mabacus_clean']
    sub42_logM = np.log10(sub42_mass)
    sub42_conc = np.interp(sub42_logM, lgM_table, c_table)
    sub42_radius = (3 * sub42_mass / (4 * np.pi * 200 * rho_m))**(1 / 3)


    names = ["lgMmin", "sigma", "lgM0", "lgM1", "alpha"]
    bounds = [(11.9, 12.9), (0.12, 0.95), (10.0, 13.0), (12.95, 13.55), (0.8, 1.35)]
    # Reproduce the notebook's exact density-matched starting point.
    # During optimization all five parameters vary independently.
    # Brighter samples start near the earlier threshold fits.
    ref_m1 = {-20.22: 13.14, -20.92: 13.53, -21.50: 13.99}.get(
        args.mag_limit, 13.14 + 0.65 * (-20.22 - args.mag_limit)
    )
    ref_sat = n_sat_given_cen(sub42_logM, ref_m1, 1.06, 11.38)
    ref_min = brentq(lambda m: np.sum(n_cen(sub42_logM, m, 0.60) * (1 + ref_sat))
                     / 500.0**3 - nbar_target, 11.0, 14.0)
    if args.mag_limit != -20.22:
        bounds[0] = (min(11.9, ref_min - 0.5), max(12.9, ref_min + 0.5))
        bounds[2] = (10.0, max(13.0, ref_min + 0.5))
        bounds[3] = (min(12.95, ref_m1 - 0.5), ref_m1 + 0.6)
    start = [ref_min, 0.60, 11.38, ref_m1, 1.06]
    best_score = np.inf

    def evaluate(x, seeds, stage):
        global best_score
        row = score_hod(*x, seeds=seeds)
        record = dict(zip(names, map(float, x)))
        record.update(mag_limit=args.mag_limit, stage=stage, seeds=list(seeds), nbar=float(row["nbar"]),
                      chi2_w=float(row["chi2_w"]), chi2_n=float(row["chi2_n"]),
                      score=float(row["score"]), w_model=row["w_model"].tolist())
        with (run_dir / "trials.jsonl").open("a") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")
        if stage == "search" and record["score"] < best_score:
            best_score = record["score"]
            (run_dir / "best.tmp").write_text(json.dumps(record, indent=2))
            (run_dir / "best.tmp").replace(run_dir / "best.json")
            print("Best", best_score, record["chi2_w"], x, flush=True)
        return record

    np.savez(run_dir / "target.npz", mag_limit=args.mag_limit, theta=theta, w=w, cov=cov, nbar=nbar_target, fit_bins=fit_bins)
    seeds = range(SEED, SEED + 2)
    with ThreadPoolExecutor(max_workers=args.seed_workers) as seed_pool:
        if args.smoke:
            print(evaluate(start, seeds, "smoke"), flush=True)
        else:
            result = differential_evolution(
                lambda x: evaluate(x, seeds, "search")["score"],
                bounds, x0=start, seed=SEED, popsize=5, maxiter=args.maxiter, polish=False,
            )
            validation = range(1001, 1009)
            summary = dict(message=str(result.message), evaluations=result.nfev,
                           bounds=dict(zip(names, bounds)),
                           reference=evaluate(start, validation, "validation"),
                           candidate=evaluate(result.x, validation, "validation"))
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
