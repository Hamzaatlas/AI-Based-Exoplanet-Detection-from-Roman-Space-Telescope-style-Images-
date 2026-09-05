# AI Exoplanet Detector (Roman Space Telescope-style)

## Install
```bash
pip install numpy scipy astropy photutils torch scikit-learn matplotlib --break-system-packages
```

## Run
```bash
python exoplanet_detector.py
```
On first run with no `./roman_images/*.fits` present, it auto-generates a
synthetic Roman WFI-style stack (500 frames, 8 stars, one with a known
transiting planet: period=3.14d, depth=1.2%) so you can see the full
pipeline work end-to-end immediately.

## Use with real Roman data
Point `Config.image_dir` at a folder of FITS frames (e.g. downloaded from
MAST for the Roman WFI, or any time-series imaging survey — HST, JWST,
TESS FFIs, ground-based surveys all work the same way since this operates
on raw pixel stacks, not a Roman-specific format).

## Pipeline stages
1. **Load FITS stack** → (time, height, width) cube + observation timestamps
2. **DAOStarFinder** → detect every star in a median reference frame
3. **Aperture photometry** (`photutils`) → raw flux per star per frame, with
   local sky-annulus background subtraction
4. **Detrending** → Savitzky-Golay filter + median-filter outlier/cosmic-ray
   rejection, normalized to relative flux
5. **Box Least Squares (BLS)** (`astropy.timeseries`) → finds the best
   candidate period/epoch/duration for periodic dips per star
6. **1D CNN** (PyTorch, Astronet/Exonet-style architecture) → classifies the
   phase-folded, binned transit shape as real transit vs. noise/systematic
7. **Output** → `results/candidates.json` with period, depth, SNR, CNN
   confidence, estimated planet radius (Earth radii); PNG plots of each
   candidate's raw + folded light curve

## Key tunables (`Config` dataclass)
- `aperture_radius`, `annulus_r_in/out` — photometry aperture sizing
- `min_period_days` / `max_period_days` — BLS search range
- `snr_threshold` — BLS SNR cutoff before CNN is even consulted
- `cnn_window` — folded light curve resolution fed to the CNN

## Improving detection quality with real data
- Replace `make_synthetic_training_set()` with labeled folded curves from
  a real archive (e.g. Kepler/TESS confirmed planets + known false
  positives) to train the CNN on real transit morphology instead of the
  synthetic bootstrap set.
- For crowded fields, swap simple aperture photometry for PSF-fitting
  photometry (`photutils.psf`) to reduce blending contamination.
- Add centroid-shift-during-transit checks to rule out background eclipsing
  binaries (a standard vetting step in real pipelines like TESS's DV).
