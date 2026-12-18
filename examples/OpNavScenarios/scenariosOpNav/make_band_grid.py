"""Grid of the flash in VIS, NIR and J, one row per frame (like the earlier figure).

Run from examples/OpNavScenarios/scenariosOpNav, for one case of a band run:
  python3 make_band_grid.py flash_runs_T0_m9_n6_s48/case_03
  python3 make_band_grid.py flash_runs_T0_m9_n6_s48/case_03 --frames 4 --half 12

Reads <case>/impact_flash_injected.csv (flash position, times, T0, dm100, electrons)
and the 16-bit frames <case>/frames/cameraImages<time>_bands.png (B, G, R = VIS, NIR, J).
Labels: band names over the columns, time in each image. Each band is shown on its own scale: (electrons - background) / noise, the same for
all frames of that band, so you can see the flash fade frame by frame.
Writes <case>/band_grid.png.
"""
import argparse, csv, glob, os, re
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--frames", type=int, default=3, help="frames to show, from the first flash frame")
ap.add_argument("--half", type=int, default=12, help="half-width of the crop in pixels")
ap.add_argument("--gain", type=float, default=11.0, help="electrons per 16-bit DN")
ap.add_argument("--before", type=int, default=0, help="also show this many frames before the flash")
a = ap.parse_args()

rows = list(csv.DictReader(open(os.path.join(a.case, "impact_flash_injected.csv"))))
if not rows:
    raise SystemExit("impact_flash_injected.csv has no flash rows")
frames = {}
for f in glob.glob(os.path.join(a.case, "frames", "cameraImages*_bands.png")):
    m = re.search(r"cameraImages(\d+(?:\.\d+)?)_bands\.png$", os.path.basename(f))
    if m:
        frames[float(m.group(1))] = f
times = np.array(sorted(frames))
if len(times) == 0:
    raise SystemExit(f"no _bands.png frames in {a.case}/frames")

r0 = rows[0]
u, v = float(r0["u_px"]), float(r0["v_px"])
ui, vi, h = int(round(u)), int(round(v)), a.half
i0 = int(np.argmin(np.abs(times - float(r0["time_s"]))))
idx = list(range(max(i0 - a.before, 0), min(i0 + a.frames, len(times))))
if i0 == 0:
    print("note: no frame before the flash was saved; background taken from the crop itself")

def crop(img):
    return img[max(vi - h, 0):vi + h + 1, max(ui - h, 0):ui + h + 1]

# background and noise per band from the last frame before the flash (or the crop's edge)
ref = cv2.imread(frames[times[i0 - 1]], cv2.IMREAD_UNCHANGED).astype(float) * a.gain if i0 > 0 else None
bands = ("VIS", "NIR", "J")
truth = {round(float(r["time_s"]), 3): r for r in rows}

fig, axs = plt.subplots(len(idx), 3, figsize=(7.2, 2.35 * len(idx)), squeeze=False)
for row, i in enumerate(idx):
    img = cv2.imread(frames[times[i]], cv2.IMREAD_UNCHANGED).astype(float) * a.gain
    tr = truth.get(round(times[i], 3))
    for c, b in enumerate(bands):
        cut = crop(img[..., c])
        base = crop(ref[..., c]) if ref is not None else cut
        bg = np.median(base)
        sd = 1.4826 * np.median(np.abs(base - bg)) or 1.0
        ax = axs[row, c]
        ax.imshow((cut - bg) / sd, cmap="gray", vmin=-3, vmax=15, interpolation="nearest")
        if row == 0:
            ax.set_title(b, fontsize=10)
        ax.text(0.03, 0.97, f"t = {times[i]:.3f} s", transform=ax.transAxes, ha="left", va="top",
                fontsize=7.5, color="white")
        ax.set_xticks([]); ax.set_yticks([])
T0 = r0.get("T0_K"); dm = r0.get("dm100_mag")
if T0 and dm:
    print(f"{os.path.normpath(a.case)}: T0 = {float(T0):,.0f} K, dm100 = {float(dm):.2f} mag")
for i in idx:
    tr = truth.get(round(times[i], 3))
    if tr:
        print(f"  t = {times[i]:.3f} s: " + ", ".join(f"{b} {float(tr['E_' + b]):,.0f} e-" for b in bands))
fig.tight_layout()
out = os.path.join(a.case, "band_grid.png")
fig.savefig(out, dpi=150)
print("saved", out)
