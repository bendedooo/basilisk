"""
Run scenario_OpNavAttOD N times, each with a different lunar impact flash.

Written against branch deniz-spk-orbit-test (773e7a3: 30 fps camera,
impactFlashDetection + live LIF geolocation, run ends at 5 min) and Vizard
branch moon-albedo-higher (280fd46).

Put this file in examples/OpNavScenarios/scenariosOpNav/ and run:
    python run_flash_cases.py
It asks two questions:
  1. how many cases the Monte Carlo batch has (N) -> N random flashes are drawn
     with SEED and saved to <RUN_NAME>_n<N>_s<SEED>/cases.json
  2. which of them to run now: "all", one case ("3"), a list ("0,4,7") or a
     range ("2-5"). Running a single case later with the same N reuses the same
     flashes and the same folder, and the batch summary covers every case run so far.
Each case also gets its own camera noise seed (see SEED_NOISE), so cases see
independent noise and re-running a case repeats its noise exactly.
Skip the questions with:  python run_flash_cases.py --n 10 --cases all

Needs the Vizard build that reads the flash from a JSON file
(vizard_flash_config.patch applied to PlanetController.cs, then rebuilt).

For each case this script:
  1. writes the flash settings to flash_runs/case_XX/flash_config.json
  2. points Vizard at it through the VIZ_FLASH_CONFIG environment variable
     (the scenario launches Vizard, and Vizard inherits the variable)
  3. runs the scenario in a fresh Python process (run(True), plots off-screen)
  4. copies the detector CSVs, the log, and the camera frames around the
     flash into the case folder
  5. prints a detection summary at the end (also saved as summary.csv),
     including each geolocation's distance from the true (injected) flash

Re-summarize an existing batch without re-running it:
    python run_flash_cases.py --summarize flash_runs_b01_4km_n10_s1

Runs are sequential: every run uses Vizard on tcp://localhost:5556.
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_NAME = "flash_runs_cis120_rs_nel"   # CIS120 rolling shutter noise, NELIOTA fades
# BAND_MODE=1 (environment): multi-band camera, flash injected in VIS/NIR/J by
# lif_band_flash.FlashInjector; Vizard draws no flash (peakIntensity 0 in its config).
BAND_MODE = os.environ.get("BAND_MODE") == "1"
RUN_NAME = os.environ.get("RUN_NAME", RUN_NAME + ("_bands" if BAND_MODE else ""))
# Batch folder = <RUN_NAME>_n<N>_s<SEED>, set in main() once N is known, so
# batches of different sizes never share (and overwrite) a folder.
OUT_DIR = os.path.join(HERE, RUN_NAME)
IMG_DIR = os.path.abspath(os.path.join(HERE, "..", "modelsOpNav", "img"))
# Run Vizard headless ("-noDisplay"): it skips drawing its main window and
# only renders the camera images Basilisk asks for. Set False to watch the runs.
NO_DISPLAY = True

# run(True): end_scenario() only calls pull_outputs(), which writes the
# detector CSVs, when showPlots is True. MPLBACKEND=Agg (set below) keeps
# plt.show() from opening windows and blocking the batch.
# With VIZ_NO_DISPLAY=1, run_vizard() is swapped for one that sets
# vizInterface.noDisplay and launches Vizard with "-noDisplay", so the
# scenario file itself does not need editing.
SCENARIO_CODE = """
import os
import scenario_OpNavAttOD as s
if os.environ.get("VIZ_NO_DISPLAY") == "1":
    _origRunVizard = s.BSKScenario.run_vizard
    def _runVizardNoDisplay(self, mode):
        viz = self.masterSim.get_DynModel().vizInterface
        viz.noDisplay = True
        viz.liveStream = False
        print("run_flash_cases: launching Vizard with -noDisplay")
        _origRunVizard(self, "-noDisplay")
    s.BSKScenario.run_vizard = _runVizardNoDisplay
s.run(True)
"""
SCENARIO_CMD = [sys.executable, "-c", SCENARIO_CODE]
VIZARD_PROCESS_NAME = "Vizard-AlbedoTest"  # used to clean up a stuck Vizard

N_CASES = 10                 # default answer to "how many cases?"
SEED = 48                    # same N + same seed -> same flashes
# Camera noise: each case gets its own seed (SEED * NOISE_SEED_STRIDE + case), passed
# to the camera through BSK_CAMERA_NOISE_SEED. Needs the Basilisk build with
# camera.noiseSeed. Set SEED_NOISE = False to go back to identical noise in every run.
SEED_NOISE = True
NOISE_SEED_STRIDE = 100000
RUN_TIMEOUT = 60 * 60        # [s] per run, generous
FRAME_WINDOW = (-0.5, 1.0)   # [s] frames kept around each flash onset

# Flash detection mode (OpNavAttOD) starts at 180 s and run() stops at 5 min = 300 s.
# Leave margin for the detector warm-up frames and the end of the run.
T_START_RANGE = (190.0, 290.0)   # [s]
DETECT_WINDOW = 1.0              # [s] after the flash ends that still counts as a hit

# ---- Flash validation (add more checks to VALIDATION_CHECKS further down)
FRAME_DT = 1.0 / 30.0      # [s] camera frame interval (30 fps)
MIN_FRAMES = 2             # a flash must be detected in at least this many frames
EVENT_GAP_FRAMES = 1.5     # detections closer than this many frame intervals are one event
EVENT_MAX_PX = 5.0         # ... and within this many pixels of the previous detection

# Nominal spot (the one you know the camera sees): UV (0.90, 0.80) ~ 144 E, 54 N.
NOMINAL_UV = (0.90, 0.80)
UV_JITTER = 0.02                 # +/- in texture units (~7 deg lon, ~4 deg lat)

PEAK_RANGE = (0.0, 1.0)          # peak emission multiplier, drawn uniformly
# Spot size. Needs the Vizard build with vizard_flash_size.patch.
# Camera: 10 deg FOV over 1024 px = 0.17 mrad/px -> ~6.8 km/px at 40,000 km.
# A real flash is unresolved (blurred only by the optics, ~1-2 px), so a
# Gaussian of sigma ~4 km (~0.6 px, FWHM ~1.4 px) is about right.
SIGMA_KM = 4.0
# Emission texture width (height = width/2). 4096 -> texels ~1.6 km (E-W at
# 54 N) x 2.7 km (N-S), small enough to draw a 4 km spot smoothly.
TEXTURE_WIDTH = 4096
# Used only if SIGMA_KM <= 0: width in UV units (original spot, ~16 x 10 km).
SIGMA_U = 0.0015
SIGMA_V = 0.0030
# Flash fade shape. "exponential" needs the Vizard exponential-flash build.
FADE_SHAPE = "exponential"   # "linear" or "exponential"
DECAY_CUTOFF_TAUS = 5.0      # exponential: Vizard switches the flash off after this many tau

# How fast the flash fades (the exponential time constant tau):
#  "neliota": from NELIOTA's measured light curves (Liakos et al. 2024, A&A 687, A14,
#             Fig. 15): the I-band magnitude drop 100 ms after peak is roughly normal,
#             mean 3.16 mag, sd 0.87 mag, observed range 1.5-5.0 mag (23 multiframe LIFs).
#             An exponential I = I_peak exp(-t/tau) drops dm = (2.5/ln10) * t/tau mag,
#             so tau = 0.1 s / (dm * ln10 / 2.5): 22-72 ms, typically 34 ms.
#  "uniform": the earlier rule, fade 0.1-0.4 s and tau = fade / 5 (20-80 ms).
DECAY_MODEL = "neliota"
NELIOTA_DM100_MEAN = 3.16    # [mag] I-band drop 100 ms after peak
NELIOTA_DM100_SD = 0.87      # [mag]
NELIOTA_DM100_RANGE = (1.5, 5.0)   # [mag] keep draws inside the observed range


def draw_decay(u):
    """One uniform number u in [0, 1) -> (fadeTime, decayTau, dm100) for one case.
    Using a single uniform draw for either model keeps every other random draw
    (start time, position) the same when the model is switched."""
    if DECAY_MODEL == "neliota":
        from statistics import NormalDist
        u = min(max(u, 1e-9), 1 - 1e-9)
        dm = NormalDist(NELIOTA_DM100_MEAN, NELIOTA_DM100_SD).inv_cdf(u)
        dm = min(max(dm, NELIOTA_DM100_RANGE[0]), NELIOTA_DM100_RANGE[1])
        tau = float(0.1 / (dm * np.log(10) / 2.5))
        return round(tau * DECAY_CUTOFF_TAUS, 3), round(tau, 4), round(dm, 2)
    fade = round(0.1 + 0.3 * u, 3)            # same as rng.uniform(0.1, 0.4)
    tau = fade / DECAY_CUTOFF_TAUS
    return fade, round(tau, 4), round(float(0.1 / (tau * np.log(10) / 2.5)), 2)


def make_cases(n, seed):
    """Random flashes around the nominal one. Edit freely, or hand-write the list."""
    rng = np.random.default_rng(seed)
    # Stratified uniform brightness: one draw in each 1/n slice of PEAK_RANGE,
    # shuffled, so 10 cases cover the whole range evenly instead of clustering.
    lo, hi = PEAK_RANGE
    peaks = lo + (hi - lo) * (np.arange(n) + rng.uniform(size=n)) / n
    rng.shuffle(peaks)
    cases = []
    for i in range(n):
        t0 = round(float(rng.uniform(*T_START_RANGE)), 2)
        fade, tau, dm100 = draw_decay(float(rng.uniform()))
        cases.append({
            "startTime": t0,
            "riseTime": 0.01,
            "fadeTime": fade,
            "fadeShape": FADE_SHAPE,
            "decayTau": tau,
            "decayCutoffTaus": DECAY_CUTOFF_TAUS,
            "dm100Mag": dm100,
            "peakIntensity": round(float(peaks[i]), 3),
            "centerU": round(NOMINAL_UV[0] + float(rng.uniform(-UV_JITTER, UV_JITTER)), 4),
            "centerV": round(NOMINAL_UV[1] + float(rng.uniform(-UV_JITTER, UV_JITTER)), 4),
            "sigmaU": SIGMA_U,
            "sigmaV": SIGMA_V,
            "sigmaKm": SIGMA_KM,
            "textureWidth": TEXTURE_WIDTH,
        })
        if SEED_NOISE:
            cases[-1]["noiseSeed"] = seed * NOISE_SEED_STRIDE + i
    return cases


def uv_to_latlon(u, v):
    """Equirectangular Moon texture: u=0.5 -> 0 deg lon, v=0.5 -> equator."""
    return (v - 0.5) * 180.0, (u - 0.5) * 360.0

def flash_duration(flash):
    """How long Vizard draws the flash [s]: rise + fade.
    Exponential fade lasts decayCutoffTaus * decayTau (same rule as PlanetController.cs).
    Old cases.json files have no fadeShape, so they count as linear."""
    if (flash.get("fadeShape", "linear").lower() == "exponential"
            and flash.get("decayTau", 0) > 0):
        fade = flash.get("decayCutoffTaus", DECAY_CUTOFF_TAUS) * flash["decayTau"]
    else:
        fade = flash["fadeTime"]
    return flash["riseTime"] + fade


def clear_images():
    if os.path.isdir(IMG_DIR):
        for f in glob.glob(os.path.join(IMG_DIR, "cameraImages*")):
            os.remove(f)


def frame_time(path):
    m = re.search(r"cameraImages(\d+(?:\.\d+)?)", os.path.basename(path))
    return float(m.group(1)) if m else None


def collect_outputs(caseDir, tRunStart, flash):
    # Detector CSVs written during this run
    for f in glob.glob(os.path.join(HERE, "*.csv")):
        if os.path.getmtime(f) >= tRunStart:
            shutil.copy2(f, caseDir)
    # Camera frames around the flash
    t0 = flash["startTime"]
    frameDir = os.path.join(caseDir, "frames")
    os.makedirs(frameDir, exist_ok=True)
    for f in glob.glob(os.path.join(IMG_DIR, "cameraImages*")):
        t = frame_time(f)
        if t is not None and t0 + FRAME_WINDOW[0] <= t <= t0 + FRAME_WINDOW[1]:
            shutil.copy2(f, frameDir)


DETECTOR_CSVS = ["impact_flash_new.csv", "impact_flash_baseline.csv", "impact_flash_VIS16.csv", "impact_flash_NIR16.csv", "impact_flash_J16.csv"]
GEOLOC_CSV = "impact_flash_locations.csv"


def read_detections(caseDir):
    """{detector csv: [times of valid detections]} from export_detector_results().

    Those files have one row per frame: time_s,valid,x,y,radius (written by
    np.savetxt, so valid is "1.0e+00"-style text).
    """
    out = {}
    for name in DETECTOR_CSVS:
        f = os.path.join(caseDir, name)
        if not os.path.exists(f):
            continue
        times = []
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    if float(row["valid"]) > 0.5:
                        times.append(float(row["time_s"]))
                except (KeyError, TypeError, ValueError):
                    pass
        out[name] = times
    return out

def read_detection_rows(caseDir, name):
    """Valid detector rows as a list of (time_s, x_px, y_px)."""
    f = os.path.join(caseDir, name)
    rows = []
    if not os.path.exists(f):
        return rows
    with open(f, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                if float(row["valid"]) > 0.5:
                    rows.append((float(row["time_s"]), float(row["x"]), float(row["y"])))
            except (KeyError, TypeError, ValueError):
                pass
    return rows


def group_events(rows):
    """Join per-frame detections into flash events: a detection joins the current
    event if it is within EVENT_GAP_FRAMES frames and EVENT_MAX_PX pixels of the
    event's last detection."""
    events = []
    for t, x, y in sorted(rows):
        if events:
            lastT, lastX, lastY = events[-1][-1]
            if (t - lastT <= EVENT_GAP_FRAMES * FRAME_DT
                    and np.hypot(x - lastX, y - lastY) <= EVENT_MAX_PX):
                events[-1].append((t, x, y))
                continue
        events.append([(t, x, y)])
    return events


# ---- Validation checks. Each takes an event (list of (t, x, y)) and returns
# ---- (passed, reason it failed). To add a rule: write a function, add it to the list.
def check_min_frames(event):
    """A real flash is seen in at least MIN_FRAMES frames; a one-frame blip is noise."""
    n = len(event)
    return n >= MIN_FRAMES, f"only {n} frame(s), need {MIN_FRAMES}"


VALIDATION_CHECKS = [check_min_frames]


def validate_event(event):
    """(validated, [reasons it failed])"""
    reasons = [msg for ok, msg in (check(event) for check in VALIDATION_CHECKS) if not ok]
    return not reasons, reasons

R_MOON_KM = 1737.4  # same sphere as lif_geolocator.py and the Vizard sigmaKm conversion


def surface_distance_km(lat1, lon1, lat2, lon2):
    """Great-circle distance on the R_MOON_KM sphere [km]."""
    p1, l1, p2, l2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2)
    return float(2 * R_MOON_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def read_geolocation(caseDir, flash, t0, tEnd):
    """Compare the LIF geolocation rows inside the flash window with the true
    (injected) flash centre.

    Truth = the centre we told Vizard to draw (centerU, centerV) as lat/lon.
    B_err_true = method B vs truth: the end-to-end error of the pipeline.
    (lif_geolocator.py no longer runs method A, so there are no A columns.)
    """
    f = os.path.join(caseDir, GEOLOC_CSV)
    if not os.path.exists(f):
        return {}
    latT, lonT = uv_to_latlon(flash["centerU"], flash["centerV"])
    first, bErr = None, []
    with open(f, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                t = float(row["time_s"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (t0 <= t <= tEnd):
                continue
            try:
                eB = surface_distance_km(float(row["B_lat_deg"]), float(row["B_lon_deg"]), latT, lonT)
            except (KeyError, TypeError, ValueError):
                eB = None   # method B gave no answer (e.g. no recent Moon disk)
            if eB is not None:
                bErr.append(eB)
            if first is None:
                first = {"t_s": round(t, 3), "B_lat_deg": row.get("B_lat_deg", ""),
                         "B_lon_deg": row.get("B_lon_deg", ""),
                         "B_err_true_km": round(eB, 2) if eB is not None else "",
                         "range_err_km": row.get("range_err_km", "")}
    if first is None:
        return {}
    first["n_rows"] = len(bErr)
    first["B_err_true_median_km"] = round(float(np.median(bErr)), 2) if bErr else ""
    return first


def summarize_case(i, flash, caseDir, status, minutes):
    lat, lon = uv_to_latlon(flash["centerU"], flash["centerV"])
    t0 = flash["startTime"]
    tEnd = t0 + flash_duration(flash) + DETECT_WINDOW
    row = {"case": i, "status": status, "noise_seed": flash.get("noiseSeed", ""),
           "t0_s": t0, "peak": flash["peakIntensity"],
           "fade_s": flash["fadeTime"], "true_lat_deg": round(lat, 3),
           "true_lon_deg": round(lon, 3), "minutes": minutes}
    for name, times in read_detections(caseDir).items():
        hits = [t for t in times if t0 <= t <= tEnd]
        key = os.path.splitext(name)[0]
        row[f"{key}_hit"] = bool(hits)
        row[f"{key}_t_first"] = round(min(hits), 3) if hits else ""
        row[f"{key}_false_alarms"] = len(times) - len(hits)
        row[f"{key}_n_frames"] = len(hits)
    for name in DETECTOR_CSVS:
        if not os.path.exists(os.path.join(caseDir, name)):
            continue
        key = os.path.splitext(name)[0]
        hit, fa, why = False, 0, []
        for ev in group_events(read_detection_rows(caseDir, name)):
            ok, reasons = validate_event(ev)
            inWindow = ev[0][0] <= tEnd and ev[-1][0] >= t0
            if not ok:
                why.append(f"t={ev[0][0]:.3f}: " + "; ".join(reasons))
            elif inWindow:
                hit = True
            else:
                fa += 1
        row[f"{key}_hit_validated"] = hit
        row[f"{key}_false_alarms_validated"] = fa
        row[f"{key}_rejected_events"] = len(why)
        row[f"{key}_rejected_why"] = " | ".join(why)
    for k, v in read_geolocation(caseDir, flash, t0, tEnd).items():
        row[f"geo_{k}"] = v
    return row


def write_summary(summary):
    keys = []
    for r in summary:  # keep column order: case info first, then results
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUT_DIR, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)

    print("\n=== SUMMARY ===")
    for name in [k[:-4] for k in keys if k.endswith("_hit")]:
        nHit = sum(bool(r.get(f"{name}_hit")) for r in summary)
        nFA = sum(int(r.get(f"{name}_false_alarms") or 0) for r in summary)
        print(f"{name}: detected {nHit}/{len(summary)} flashes, {nFA} detections outside flash windows")
        if f"{name}_hit_validated" in keys:
            nV = sum(bool(r.get(f"{name}_hit_validated")) for r in summary)
            nFAv = sum(int(r.get(f"{name}_false_alarms_validated") or 0) for r in summary)
            print(f"  validated (>= {MIN_FRAMES} frames): {nV}/{len(summary)} flashes, "
                  f"{nFAv} false alarms")
    bErr = [r["geo_B_err_true_median_km"] for r in summary if r.get("geo_B_err_true_median_km") != "" and "geo_B_err_true_median_km" in r]
    if bErr:
        print(f"Method B vs true flash position: median {np.median(bErr):.1f} km, "
              f"max {np.max(bErr):.1f} km over {len(bErr)} located flashes")
    print(f"Details: {os.path.join(OUT_DIR, 'summary.csv')}")




def _offset_km(lat, lon, latT, lonT):
    """Signed (north, east) offset of (lat, lon) from the truth [km], or None."""
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    dN = np.radians(lat - latT) * R_MOON_KM
    dLon = (lon - lonT + 180.0) % 360.0 - 180.0
    dE = np.radians(dLon) * R_MOON_KM * np.cos(np.radians(latT))
    return float(dN), float(dE)


def write_results_table(summary, cases):
    """One row per case: the flash we injected (inputs) next to what came out (results).

    Saved as results_table.csv in the batch folder and printed as a table.
    """
    det = "impact_flash_new"
    rows = []
    for r in summary:
        c = cases[r["case"]]
        latT, lonT = r["true_lat_deg"], r["true_lon_deg"]
        hit = r.get(f"{det}_hit")
        tFirst = r.get(f"{det}_t_first", "")
        b = _offset_km(r.get("geo_B_lat_deg"), r.get("geo_B_lon_deg"), latT, lonT)
        f2 = lambda x: "" if x is None or x == "" else round(float(x), 1)
        rows.append({
            # ---- inputs
            "case": r["case"],
            "noise_seed": c.get("noiseSeed", ""),
            "t0_s": c["startTime"],
            "peak": c["peakIntensity"],
            "duration_s": round(flash_duration(c), 3),
            "shape": c.get("fadeShape", "linear"),
            "tau_s": c.get("decayTau", ""),
            "dm100_mag": c.get("dm100Mag", ""),
            "sigma_km": c.get("sigmaKm", ""),
            "true_lat_deg": round(latT, 2),
            "true_lon_deg": round(lonT, 2),
            # ---- results
            "detected": "yes" if hit else "no",
            "delay_ms": round((float(tFirst) - c["startTime"]) * 1000) if tFirst != "" else "",
            "frames": r.get(f"{det}_n_frames", ""),
            "false_alarms": r.get(f"{det}_false_alarms", ""),
            "validated": "yes" if r.get(f"{det}_hit_validated") else "no",
            "false_alarms_validated": r.get(f"{det}_false_alarms_validated", ""),
            "rejected": r.get(f"{det}_rejected_events", ""),
            "B_err_km": f2(r.get("geo_B_err_true_km")),
            "B_dN_km": f2(b[0]) if b else "",
            "B_dE_km": f2(b[1]) if b else "",
            "B_err_median_km": f2(r.get("geo_B_err_true_median_km")),
            "range_err_km": f2(r.get("geo_range_err_km")),
        })
    path = os.path.join(OUT_DIR, "results_table.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cols = list(rows[0])
    widths = {k: max(len(k), *(len(str(rw[k])) for rw in rows)) for k in cols}
    nIn = cols.index("detected")
    line = lambda vals: "  ".join(str(v).rjust(widths[k]) for k, v in zip(cols, vals))
    print("\n=== INPUTS vs RESULTS ===")
    head = line(cols)
    split = len(line(cols[:nIn]))
    print(" " * 0 + "INPUTS".ljust(split) + "  | RESULTS (first detection frame; errors vs true flash position)")
    print(head)
    print("-" * len(head))
    for rw in rows:
        print(line([rw[k] for k in cols]))
    print(f"Saved: {path}")


def summarize_existing():
    """Rebuild summary.csv for an existing batch without re-running anything."""
    with open(os.path.join(OUT_DIR, "cases.json")) as fh:
        cases = json.load(fh)
    old = {}
    oldPath = os.path.join(OUT_DIR, "summary.csv")
    if os.path.exists(oldPath):
        with open(oldPath, newline="") as fh:
            old = {int(r["case"]): r for r in csv.DictReader(fh)}
    summary = []
    for i, flash in enumerate(cases):
        caseDir = os.path.join(OUT_DIR, f"case_{i:02d}")
        if not os.path.isdir(caseDir):
            continue
        prev = old.get(i, {})
        summary.append(summarize_case(i, flash, caseDir, prev.get("status", ""), prev.get("minutes", "")))
    write_summary(summary)
    write_results_table(summary, cases)


def batch_dir(n, seed):
    return os.path.join(HERE, f"{RUN_NAME}_n{n}_s{seed}")


def ask(prompt, default):
    """input() with a default; returns the default when there is no terminal."""
    if not sys.stdin.isatty():
        return default
    ans = input(f"{prompt} [{default}]: ").strip()
    return ans or default


def parse_case_selection(text, n):
    """'all' | '3' | '0,4,7' | '2-5' | '0,3-5,9'  ->  sorted list of case indices."""
    text = text.strip().lower()
    if text in ("all", "a", "*"):
        return list(range(n))
    picked = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            lo, hi = int(lo), int(hi)
            if lo > hi:
                lo, hi = hi, lo
            picked.update(range(lo, hi + 1))
        else:
            picked.add(int(part))
    bad = sorted(i for i in picked if not 0 <= i < n)
    if bad:
        raise ValueError(f"case(s) {bad} outside 0..{n - 1}")
    if not picked:
        raise ValueError("no cases selected")
    return sorted(picked)


def print_cases(cases):
    print(f"\n{'case':>4}  {'t0_s':>7}  {'peak':>5}  {'dur_s':>6}  {'shape':>11}  "
          f"{'lat':>6}  {'lon':>7}")
    for i, c in enumerate(cases):
        lat, lon = uv_to_latlon(c["centerU"], c["centerV"])
        print(f"{i:>4}  {c['startTime']:>7.2f}  {c['peakIntensity']:>5.3f}  "
              f"{flash_duration(c):>6.3f}  {c.get('fadeShape', 'linear'):>11}  "
              f"{lat:>6.2f}  {lon:>7.2f}")


def run_case(i, flash):
    """Run one case; returns its summary row."""
    caseDir = os.path.join(OUT_DIR, f"case_{i:02d}")
    os.makedirs(caseDir, exist_ok=True)
    cfgPath = os.path.join(caseDir, "flash_config.json")
    with open(cfgPath, "w") as fh:
        # band runs: Vizard must not draw the flash, the injector adds it per band
        json.dump(dict(flash, peakIntensity=0.0) if BAND_MODE else flash, fh, indent=2)

    lat, lon = uv_to_latlon(flash["centerU"], flash["centerV"])
    print(f"\n=== case {i:02d}: t0={flash['startTime']} s, peak={flash['peakIntensity']}, "
          f"{flash.get('fadeShape', 'linear')} fade={flash_duration(flash):.3f} s, "
          f"tau={flash.get('decayTau', '-')} s, lat={lat:.1f}, lon={lon:.1f}, "
          f"noise seed={flash.get('noiseSeed', 'none')} ===", flush=True)

    clear_images()
    env = dict(os.environ, VIZ_FLASH_CONFIG=cfgPath, MPLBACKEND="Agg",
               VIZ_NO_DISPLAY="1" if NO_DISPLAY else "0")
    env.pop("BSK_CAMERA_NOISE_SEED", None)
    if "noiseSeed" in flash:
        env["BSK_CAMERA_NOISE_SEED"] = str(flash["noiseSeed"])
    tRunStart = time.time()
    status = "ok"
    with open(os.path.join(caseDir, "run.log"), "w") as log:
        try:
            rc = subprocess.run(SCENARIO_CMD, cwd=HERE, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=RUN_TIMEOUT).returncode
            if rc != 0:
                newCsv = os.path.join(HERE, "impact_flash_new.csv")
                if os.path.exists(newCsv) and os.path.getmtime(newCsv) >= tRunStart:
                    # Outputs were written; the crash happened afterwards
                    # (e.g. while Python shut down).
                    status = f"ok (exit {rc} after writing outputs)"
                else:
                    status = f"failed (exit {rc}), see run.log"
        except subprocess.TimeoutExpired:
            status = "timed out"
    with open(os.path.join(caseDir, "run.log"), errors="replace") as log:
        if "Noise is NOT seeded" in log.read():
            status += " [noise NOT seeded: rebuild Basilisk]"
    # Make sure no Vizard is left holding port 5556 for the next run
    subprocess.run(["pkill", "-f", VIZARD_PROCESS_NAME], check=False)
    time.sleep(2)

    collect_outputs(caseDir, tRunStart, flash)
    row = summarize_case(i, flash, caseDir, status,
                         round((time.time() - tRunStart) / 60, 1))
    print(f"case {i:02d}: {status}  {row}", flush=True)
    return row


def main(n=None, selection=None):
    global OUT_DIR

    # ---- 1. How many cases in the Monte Carlo batch?
    while n is None:
        try:
            n = int(ask("How many cases in the Monte Carlo batch?", str(N_CASES)))
            if n < 1:
                raise ValueError
        except ValueError:
            print("  Enter a whole number of 1 or more.")
            n = None
    cases = make_cases(n, SEED)
    OUT_DIR = batch_dir(n, SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    # Same N and seed should give the same flashes. If the settings at the top of
    # this file changed since the folder was made, say so before mixing them.
    casesPath = os.path.join(OUT_DIR, "cases.json")
    if os.path.exists(casesPath):
        with open(casesPath) as fh:
            old = json.load(fh)
        if old != cases:
            print(f"\nWARNING: {casesPath} holds different flashes than the current settings")
            print("(a setting at the top of this file changed since that batch was made).")
            if ask("Overwrite it with the new flashes? Earlier case results may no longer match", "n").lower() not in ("y", "yes"):
                print("Stopped. Change RUN_NAME or SEED to start a separate batch.")
                return
    with open(casesPath, "w") as fh:
        json.dump(cases, fh, indent=2)

    print(f"\nBatch: {OUT_DIR}  ({n} cases, seed {SEED})")
    print_cases(cases)

    # ---- 2. Which cases to run now?
    toRun = None
    while toRun is None:
        text = selection if selection is not None else ask(
            f"\nWhich case(s) to run? 'all', one number, a list (0,4,7) or a range (2-5)", "all")
        try:
            toRun = parse_case_selection(text, n)
        except ValueError as e:
            if selection is not None:   # bad --cases value: nothing to re-ask
                print(f"--cases {selection!r}: {e}.")
                return
            print(f"  {e}. Try again.")
            toRun = None
    print(f"Running case(s): {', '.join(str(i) for i in toRun)}")

    # ---- 3. Run them
    newRows = {i: run_case(i, cases[i]) for i in toRun}

    # ---- 4. Summary over every case of this batch run so far (earlier runs keep
    # their status and minutes from the previous summary.csv)
    old = {}
    oldPath = os.path.join(OUT_DIR, "summary.csv")
    if os.path.exists(oldPath):
        with open(oldPath, newline="") as fh:
            old = {int(r["case"]): r for r in csv.DictReader(fh)}
    summary = []
    for i, flash in enumerate(cases):
        if i in newRows:
            summary.append(newRows[i])
        elif os.path.isdir(os.path.join(OUT_DIR, f"case_{i:02d}")):
            prev = old.get(i, {})
            summary.append(summarize_case(i, flash, os.path.join(OUT_DIR, f"case_{i:02d}"),
                                          prev.get("status", ""), prev.get("minutes", "")))
    print(f"\nSummary covers {len(summary)} of {n} cases run so far in this batch.")
    write_summary(summary)
    write_results_table(summary, cases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Monte Carlo batch of lunar impact flash runs.")
    ap.add_argument("--n", type=int, help="number of cases in the batch (skips the question)")
    ap.add_argument("--cases", help="'all', '3', '0,4,7' or '2-5' (skips the question)")
    ap.add_argument("--summarize", nargs="?", const="", metavar="BATCH_FOLDER",
                    help="only rebuild summary.csv for an existing batch folder")
    args = ap.parse_args()
    if args.summarize is not None:
        if args.summarize:
            OUT_DIR = os.path.join(HERE, args.summarize)
        summarize_existing()
    else:
        main(args.n, args.cases)
