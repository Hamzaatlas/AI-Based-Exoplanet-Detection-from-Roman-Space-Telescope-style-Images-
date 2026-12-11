"""
AI-Based Exoplanet Detection from Roman Space Telescope-style Images
=====================================================================

Pipeline:
1. Load a sequence of stellar images (FITS format, as Roman/HST/JWST produce)
2. Perform aperture photometry to extract light curves for each detected star
3. Detrend / normalize the light curves
4. Run a 1D CNN classifier to flag periodic transit-like dips
5. Fold candidate signals on best-fit period and estimate planet radius

Roman's actual data products are FITS image cubes from its Wide Field
Instrument. This script works on real or simulated FITS stacks.

Dependencies:
    pip install numpy scipy astropy photutils torch scikit-learn matplotlib --break-system-packages

Author: MOHAMED HAMZA JMAL
"""

import os
import glob
import json
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.timeseries import BoxLeastSquares
from photutils.detection import DAOStarFinder
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry
from scipy.signal import savgol_filter
from scipy.ndimage import median_filter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import asdf
from astroquery.mast import MastMissions


# --------------------------------------------------------------------------
# 1. CONFIG
# --------------------------------------------------------------------------

@dataclass
class Config:
    # --- data source ---
    program: int = 1059              # commissioning program (1059/1060/1061 made the First Images)
    max_files: int = 200
    cache_dir: str = "./roman_cache"
    detector: Optional[str] = None   # e.g. "WFI01"; keep one detector so the stars stay on the same pixels
    # --- rest unchanged ---
    output_dir: str = "./results"
    aperture_radius: float = 5.0
    annulus_r_in: float = 8.0
    annulus_r_out: float = 12.0
    detection_fwhm: float = 3.0
    detection_threshold_sigma: float = 5.0
    cnn_window: int = 201
    min_period_days: float = 0.5
    max_period_days: float = 20.0
    bls_n_periods: int = 5000
    snr_threshold: float = 7.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"



def _open_asdf_image(path):
    """Return (2D image in e-/s, MJD time) from one Roman L2 ASDF file."""
    try:
        import roman_datamodels as rdm
        with rdm.open(path) as dm:
            img = np.array(dm.data, dtype=np.float64)
            t = dm.meta.exposure.mid_time.mjd      # astropy Time
    except Exception:
        with asdf.open(path) as af:
            r = af["roman"]
            img = np.array(r["data"], dtype=np.float64)
            t = r["meta"]["exposure"]["mid_time"].mjd
    return img, float(t)



# --------------------------------------------------------------------------
# 2. IMAGE LOADING + STAR DETECTION
# --------------------------------------------------------------------------

def load_image_stack(cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    os.makedirs(cfg.cache_dir, exist_ok=True)
    missions = MastMissions(mission="roman_wfi")
    results = missions.query_criteria(program=cfg.program, limit=2000)
    print(f"{len(results)} datasets returned for program {cfg.program}")

    cal_files, seen_types = [], {}
    for row in results[:300]:
        prods = missions.get_product_list(results[results["fileSetName"] == row["fileSetName"]])
        col = next((c for c in ("filename", "product_name", "productFilename") if c in prods.colnames), None)
        if col is None:
            raise RuntimeError(f"Unknown product columns: {prods.colnames}")
        for p, name in zip(prods, map(str, prods[col])):
            suffix = "_".join(os.path.basename(name).split("_")[-1:])
            seen_types[suffix] = seen_types.get(suffix, 0) + 1
            if name.endswith("_cal.asdf"):
                cal_files.append(p)
        if len(cal_files) >= cfg.max_files:
            break

    print("File types seen:", seen_types)
    if not cal_files:
        raise RuntimeError(
            "No L2 '_cal.asdf' exposures found. This program only has coadd mosaics, "
            "which have no time axis, so a transit search is impossible on them."
        )

    from astropy.table import vstack
    sel = vstack(cal_files[:cfg.max_files])
    missions.download_products(sel, download_dir=cfg.cache_dir, flat=True)

    frames, times = [], []
    col = "filename" if "filename" in sel.colnames else "product_name"
    for name in map(str, sel[col]):
        img, t = _open_asdf_image(os.path.join(cfg.cache_dir, os.path.basename(name)))
        frames.append(img); times.append(t)

    order = np.argsort(times)
    cube = np.stack([frames[i] for i in order])
    cube = np.nan_to_num(cube, nan=np.nanmedian(cube))
    t = np.array(times)[order]
    return cube, t - t.min()


def detect_stars(reference_frame: np.ndarray, fwhm: float, threshold_sigma: float):
    """Run DAOStarFinder on a median reference frame to get star centroids."""
    mean, median, std = sigma_clipped_stats(reference_frame, sigma=3.0)
    finder = DAOStarFinder(fwhm=fwhm, threshold=threshold_sigma * std)
    sources = finder(reference_frame - median)
    if sources is None or len(sources) == 0:
        raise RuntimeError("No stars detected in reference frame — check FWHM/threshold settings.")
    positions = np.transpose((sources["xcentroid"], sources["ycentroid"]))
    return positions, sources


# --------------------------------------------------------------------------
# 3. PHOTOMETRY -> LIGHT CURVES
# --------------------------------------------------------------------------

def extract_light_curves(cube: np.ndarray, positions: np.ndarray, cfg: Config) -> np.ndarray:
    """
    For each star position, do aperture photometry with local sky annulus
    subtraction across every frame in the cube.

    Returns array of shape (n_stars, n_frames) of background-subtracted flux.
    """
    n_frames = cube.shape[0]
    n_stars = len(positions)
    fluxes = np.zeros((n_stars, n_frames))

    aperture = CircularAperture(positions, r=cfg.aperture_radius)
    annulus = CircularAnnulus(positions, r_in=cfg.annulus_r_in, r_out=cfg.annulus_r_out)

    for t in range(n_frames):
        frame = cube[t]
        phot_table = aperture_photometry(frame, aperture)
        ann_table = aperture_photometry(frame, annulus)

        ann_area = annulus.area
        ap_area = aperture.area
        bkg_mean = ann_table["aperture_sum"] / ann_area
        bkg_sub_flux = phot_table["aperture_sum"] - bkg_mean * ap_area

        fluxes[:, t] = bkg_sub_flux

    return fluxes


def normalize_light_curve(flux: np.ndarray, window: int = 51, poly: int = 2) -> np.ndarray:
    """Detrend with a Savitzky-Golay filter and normalize to median 1.0, remove outliers."""
    flux = flux.copy()
    finite = np.isfinite(flux)
    if finite.sum() < window:
        window = max(5, finite.sum() // 2 * 2 + 1)

    # Median-filter based outlier rejection (cosmic rays, bad pixels)
    med = median_filter(flux, size=5)
    resid = flux - med
    sigma = np.nanstd(resid)
    bad = np.abs(resid) > 5 * sigma
    flux[bad] = med[bad]

    if window >= 5 and window < len(flux):
        if window % 2 == 0:
            window += 1
        trend = savgol_filter(flux, window_length=window, polyorder=min(poly, window - 1))
    else:
        trend = np.full_like(flux, np.nanmedian(flux))

    trend[trend == 0] = np.nanmedian(flux[flux != 0]) if np.any(flux != 0) else 1.0
    norm = flux / trend
    return norm


# --------------------------------------------------------------------------
# 4. TRANSIT SEARCH (Box Least Squares) — candidate period/epoch/duration
# --------------------------------------------------------------------------

@dataclass
class TransitCandidate:
    star_index: int
    period_days: float
    t0: float
    duration_days: float
    depth: float
    snr: float
    folded_view: np.ndarray = field(default_factory=lambda: np.array([]))


def bls_search(time: np.ndarray, flux: np.ndarray, cfg: Config) -> Optional[TransitCandidate]:
    """Run Box Least Squares to find the best periodic dip candidate."""
    mask = np.isfinite(flux) & np.isfinite(time)
    if mask.sum() < 20:
        return None

    t, f = time[mask], flux[mask]
    durations = np.linspace(0.01, 0.5, 10)  # days
    try:
        bls = BoxLeastSquares(t, f)
        periods = np.linspace(cfg.min_period_days, cfg.max_period_days, cfg.bls_n_periods)
        result = bls.power(periods, durations)
    except Exception:
        return None

    best_idx = np.argmax(result.power)
    period = result.period[best_idx]
    duration = result.duration[best_idx]
    t0 = result.transit_time[best_idx]
    depth = result.depth[best_idx]
    depth_snr = result.depth_snr[best_idx] if hasattr(result, "depth_snr") else 0.0

    return TransitCandidate(
        star_index=-1,
        period_days=float(period),
        t0=float(t0),
        duration_days=float(duration),
        depth=float(depth),
        snr=float(depth_snr),
    )


def fold_and_bin(time: np.ndarray, flux: np.ndarray, period: float, t0: float,
                  n_bins: int) -> np.ndarray:
    """Phase-fold the light curve and bin into a fixed-length vector for the CNN."""
    phase = ((time - t0 + 0.5 * period) % period) / period - 0.5
    order = np.argsort(phase)
    phase, f = phase[order], flux[order]

    bin_edges = np.linspace(-0.5, 0.5, n_bins + 1)
    binned = np.full(n_bins, 1.0)
    for i in range(n_bins):
        sel = (phase >= bin_edges[i]) & (phase < bin_edges[i + 1])
        if np.any(sel):
            binned[i] = np.nanmedian(f[sel])
    # fill any empty bins by interpolation
    nanmask = np.isnan(binned)
    if nanmask.any() and not nanmask.all():
        binned[nanmask] = np.interp(np.flatnonzero(nanmask), np.flatnonzero(~nanmask), binned[~nanmask])
    return binned


# --------------------------------------------------------------------------
# 5. CNN CLASSIFIER — distinguishes real transits from noise/systematics
# --------------------------------------------------------------------------

class TransitCNN(nn.Module):
    """1D CNN over the phase-folded, binned light curve (à la Astronet/Exonet)."""

    def __init__(self, input_len: int = 201):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.net(x)
        return self.classifier(x)


class FoldedCurveDataset(Dataset):
    """Wraps folded/binned curves + binary labels (1=transit, 0=not) for training."""

    def __init__(self, curves: np.ndarray, labels: np.ndarray):
        self.curves = torch.tensor(curves, dtype=torch.float32).unsqueeze(1)  # (N,1,L)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.curves)

    def __getitem__(self, idx):
        return self.curves[idx], self.labels[idx]


def train_cnn(model: TransitCNN, train_curves: np.ndarray, train_labels: np.ndarray,
              cfg: Config, epochs: int = 20, batch_size: int = 32, lr: float = 1e-3):
    dataset = FoldedCurveDataset(train_curves, train_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = model.to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        avg = total_loss / len(dataset)
        print(f"  epoch {epoch+1:3d}/{epochs}  loss={avg:.4f}")
    return model


def predict_cnn(model: TransitCNN, curve: np.ndarray, cfg: Config) -> float:
    model.eval()
    with torch.no_grad():
        x = torch.tensor(curve, dtype=torch.float32).view(1, 1, -1).to(cfg.device)
        prob = model(x).item()
    return prob


# --------------------------------------------------------------------------
# 6. SYNTHETIC DATA GENERATION (for demo / training when no real Roman data on hand)
# --------------------------------------------------------------------------

def make_synthetic_fits_stack(cfg: Config, n_frames: int = 500, img_size: int = 64,
                               n_stars: int = 8, seed: int = 42):
    """
    Builds a synthetic stack of FITS images simulating Roman WFI frames of a
    star field, with one star hosting a transiting planet. Useful when the
    user has no real Roman data on hand yet, or for quickly testing the
    pipeline end-to-end.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(cfg.image_dir, exist_ok=True)

    star_x = rng.uniform(8, img_size - 8, n_stars)
    star_y = rng.uniform(8, img_size - 8, n_stars)
    star_flux = rng.uniform(2000, 8000, n_stars)

    cadence_days = cfg.cadence_minutes / (24 * 60)
    time_days = np.arange(n_frames) * cadence_days

    # planet on star index 0
    planet_period = 3.14
    planet_t0 = 0.6
    planet_depth = 0.012
    planet_duration = 0.11

    yy, xx = np.mgrid[0:img_size, 0:img_size]

    for t_idx, t in enumerate(time_days):
        frame = rng.normal(50, 5, size=(img_size, img_size))  # background + read noise

        for s in range(n_stars):
            flux = star_flux[s]
            if s == 0:
                phase = ((t - planet_t0 + 0.5 * planet_period) % planet_period) / planet_period - 0.5
                in_transit = np.abs(phase) < (planet_duration / planet_period) / 2
                if in_transit:
                    flux *= (1 - planet_depth)
            psf = flux * np.exp(-(((xx - star_x[s]) ** 2 + (yy - star_y[s]) ** 2) / (2 * 1.8 ** 2)))
            frame += rng.poisson(np.clip(psf, 0, None)).astype(np.float64)

        hdu = fits.PrimaryHDU(frame)
        hdu.header["MJD-OBS"] = 60000.0 + t
        hdu.header["TELESCOP"] = "ROMAN"
        hdu.header["INSTRUME"] = "WFI"
        hdu.writeto(os.path.join(cfg.image_dir, f"frame_{t_idx:04d}.fits"), overwrite=True)

    print(f"Synthetic Roman-style stack written: {n_frames} frames -> {cfg.image_dir}")
    print(f"Injected planet: period={planet_period}d, depth={planet_depth}, star_index=0")


def make_synthetic_training_set(n_pos: int = 400, n_neg: int = 400, n_bins: int = 201, seed: int = 0):
    """Generate labeled folded curves to pretrain the CNN before real candidates exist."""
    rng = np.random.default_rng(seed)
    curves, labels = [], []

    for _ in range(n_pos):
        curve = np.ones(n_bins) + rng.normal(0, 0.002, n_bins)
        depth = rng.uniform(0.003, 0.03)
        width = rng.integers(int(n_bins * 0.03), int(n_bins * 0.12))
        center = n_bins // 2
        curve[center - width // 2: center + width // 2] -= depth
        curves.append(curve)
        labels.append(1.0)

    for _ in range(n_neg):
        curve = np.ones(n_bins) + rng.normal(0, 0.003, n_bins)
        if rng.random() < 0.3:  # add sinusoidal systematic (not a real transit)
            curve += 0.005 * np.sin(np.linspace(0, rng.uniform(1, 4) * np.pi, n_bins))
        curves.append(curve)
        labels.append(0.0)

    curves = np.array(curves)
    labels = np.array(labels)
    idx = rng.permutation(len(curves))
    return curves[idx], labels[idx]


# --------------------------------------------------------------------------
# 7. FULL PIPELINE
# --------------------------------------------------------------------------

def run_pipeline(cfg: Config):
    os.makedirs(cfg.output_dir, exist_ok=True)

    print("[1/6] Loading image stack...")
    cube, time_days = load_image_stack(cfg)
    print(f"      -> {cube.shape[0]} frames, {cube.shape[1]}x{cube.shape[2]} px")

    print("[2/6] Detecting stars in reference frame...")
    reference = np.median(cube, axis=0)
    positions, sources = detect_stars(reference, cfg.detection_fwhm, cfg.detection_threshold_sigma)
    print(f"      -> {len(positions)} stars detected")

    print("[3/6] Extracting light curves (aperture photometry)...")
    raw_fluxes = extract_light_curves(cube, positions, cfg)

    print("[4/6] Normalizing / detrending light curves...")
    norm_fluxes = np.array([normalize_light_curve(raw_fluxes[i]) for i in range(raw_fluxes.shape[0])])

    print("[5/6] Training CNN on synthetic labeled examples (bootstrap)...")
    train_curves, train_labels = make_synthetic_training_set(n_bins=cfg.cnn_window)
    model = TransitCNN(input_len=cfg.cnn_window)
    model = train_cnn(model, train_curves, train_labels, cfg, epochs=15)

    print("[6/6] Running BLS + CNN classification per star...")
    candidates = []
    for i in range(norm_fluxes.shape[0]):
        cand = bls_search(time_days, norm_fluxes[i], cfg)
        if cand is None:
            continue
        cand.star_index = i
        folded = fold_and_bin(time_days, norm_fluxes[i], cand.period_days, cand.t0, cfg.cnn_window)
        cand.folded_view = folded
        cnn_prob = predict_cnn(model, folded, cfg)

        if cand.snr >= cfg.snr_threshold and cnn_prob >= 0.5:
            candidates.append((cand, cnn_prob))
            print(f"      Star {i}: period={cand.period_days:.3f}d  depth={cand.depth:.5f}  "
                  f"BLS_SNR={cand.snr:.2f}  CNN_prob={cnn_prob:.3f}  -> CANDIDATE")
        else:
            print(f"      Star {i}: period={cand.period_days:.3f}d  BLS_SNR={cand.snr:.2f}  "
                  f"CNN_prob={cnn_prob:.3f}  -> rejected")

    save_results(candidates, time_days, norm_fluxes, cfg)
    return candidates


def save_results(candidates, time_days, norm_fluxes, cfg: Config):
    summary = []
    for cand, prob in candidates:
        # Rough Neptune/Earth-scale radius estimate assuming solar-radius host
        r_earth_per_r_sun = 109.2
        planet_radius_est = np.sqrt(max(cand.depth, 0)) * r_earth_per_r_sun

        summary.append({
            "star_index": cand.star_index,
            "period_days": round(cand.period_days, 4),
            "t0": round(cand.t0, 4),
            "duration_days": round(cand.duration_days, 4),
            "depth": round(cand.depth, 6),
            "bls_snr": round(cand.snr, 3),
            "cnn_probability": round(prob, 4),
            "est_planet_radius_earth": round(float(planet_radius_est), 3),
        })

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        ax1.plot(time_days, norm_fluxes[cand.star_index], ".", ms=2, color="steelblue")
        ax1.set_title(f"Star {cand.star_index} — raw light curve")
        ax1.set_xlabel("Time (days)")
        ax1.set_ylabel("Normalized flux")

        ax2.plot(cand.folded_view, "-", color="darkorange")
        ax2.set_title(f"Folded @ P={cand.period_days:.3f}d (CNN p={prob:.2f})")
        ax2.set_xlabel("Phase bin")
        ax2.set_ylabel("Normalized flux")

        plt.tight_layout()
        outpath = os.path.join(cfg.output_dir, f"candidate_star{cand.star_index}.png")
        plt.savefig(outpath, dpi=130)
        plt.close(fig)

    with open(os.path.join(cfg.output_dir, "candidates.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved {len(summary)} candidate report(s) + plots to {cfg.output_dir}/")


# --------------------------------------------------------------------------
# 8. ENTRY POINT
# --------------------------------------------------------------------------
def load_image_stack(cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    os.makedirs(cfg.cache_dir, exist_ok=True)
    missions = MastMissions(mission="roman_wfi")
    results = missions.query_criteria(program=cfg.program, limit=2000)
    print(f"{len(results)} datasets returned for program {cfg.program}")

    cal_files, seen_types = [], {}
    for row in results[:300]:
        prods = missions.get_product_list(results[results["fileSetName"] == row["fileSetName"]])
        col = next((c for c in ("filename", "product_name", "productFilename") if c in prods.colnames), None)
        if col is None:
            raise RuntimeError(f"Unknown product columns: {prods.colnames}")
        for p, name in zip(prods, map(str, prods[col])):
            suffix = "_".join(os.path.basename(name).split("_")[-1:])
            seen_types[suffix] = seen_types.get(suffix, 0) + 1
            if name.endswith("_cal.asdf"):
                cal_files.append(p)
        if len(cal_files) >= cfg.max_files:
            break

    print("File types seen:", seen_types)
    if not cal_files:
        raise RuntimeError(
            "No L2 '_cal.asdf' exposures found. This program only has coadd mosaics, "
            "which have no time axis, so a transit search is impossible on them."
        )

    from astropy.table import vstack
    sel = vstack(cal_files[:cfg.max_files])
    missions.download_products(sel, download_dir=cfg.cache_dir, flat=True)

    frames, times = [], []
    col = "filename" if "filename" in sel.colnames else "product_name"
    for name in map(str, sel[col]):
        img, t = _open_asdf_image(os.path.join(cfg.cache_dir, os.path.basename(name)))
        frames.append(img); times.append(t)

    order = np.argsort(times)
    cube = np.stack([frames[i] for i in order])
    cube = np.nan_to_num(cube, nan=np.nanmedian(cube))
    t = np.array(times)[order]
    return cube, t - t.min()


if __name__ == "__main__":
    run_pipeline(Config())
