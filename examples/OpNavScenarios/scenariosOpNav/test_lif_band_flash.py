#
#  Tests for lif_band_flash.py (plain numpy, no Basilisk needed):
#      python -m pytest test_lif_band_flash.py -q
#
import numpy as np
import pytest

import lif_band_flash as lbf
import lif_geolocator as geo


# ---------------------------------------------------------------- photometry

def test_planck_band_matches_narrow_band_estimate():
    # A 1 nm band ~ M_p at its centre times 1 nm.
    T, lam = 3000.0, 1000e-9
    band = lbf.Band("narrow", 999.5, 1000.5, qe=1.0)
    x = lbf.H * lbf.C / (lam * lbf.K_B * T)
    expected = 2 * np.pi * lbf.C / lam ** 4 / np.expm1(x) * 1e-9
    assert lbf.photon_exitance_band(T, band) == pytest.approx(expected, rel=1e-4)


def test_planck_scales_with_qe_and_vectorizes():
    T = np.array([2000.0, 3000.0, 4000.0])
    a = lbf.photon_exitance_band(T, lbf.Band("a", 700, 900, 1.0))
    b = lbf.photon_exitance_band(T, lbf.Band("b", 700, 900, 0.5))
    assert a.shape == (3,) and np.allclose(b, 0.5 * a)
    assert np.all(np.diff(a) > 0)          # hotter -> brighter


def test_droplet_cooling_obeys_radiation_law():
    T0, d = 3000.0, 2e-4
    a = 6 * lbf.SIGMA_SB / (2400.0 * 1300.0 * d)
    assert lbf.droplet_temperature(0.0, T0, d) == pytest.approx(T0)
    t, h = 0.02, 1e-6
    dTdt = (lbf.droplet_temperature(t + h, T0, d) - lbf.droplet_temperature(t - h, T0, d)) / (2 * h)
    assert dTdt == pytest.approx(-a * lbf.droplet_temperature(t, T0, d) ** 4, rel=1e-5)


@pytest.mark.parametrize("dm", [1.5, 3.16, 5.0])
@pytest.mark.parametrize("T0", [2500.0, 3500.0, 4500.0])
def test_calibration_hits_neliota_drop(T0, dm):
    d = lbf.diameter_for_dm100(T0, dm)
    drop = lbf.FlashModel(T0, 1.0, d).band_magnitude_drop(lbf.NELIOTA_I, 0.1)
    assert drop == pytest.approx(dm, abs=1e-3)


def test_short_wavelengths_fade_faster():
    d = lbf.diameter_for_dm100(3000.0, 3.16)
    f = lbf.FlashModel(3000.0, 1.0, d)
    drops = [f.band_magnitude_drop(b, 0.1) for b in (lbf.VIS, lbf.NIR, lbf.J)]
    assert drops[0] > drops[1] > drops[2] > 0


def test_exposure_integration_of_steady_source():
    # Huge droplets barely cool: E = rate * t_exp.
    f = lbf.FlashModel(3000.0, 10.0, 1e3, rise_s=0.0)
    kw = dict(distance_m=4e7, aperture_m2=np.pi * 0.0254 ** 2)
    rate = f.band_rate(0.0, lbf.VIS, **kw)
    E = lbf.electrons_per_frame(f, lbf.VIS, [0.0, 0.05], 0.03, **kw)
    assert np.allclose(E, rate * 0.03, rtol=1e-4)


def test_rate_follows_anisotropy_convention():
    # N = A Phi A_ap tau / (f pi d^2): f = 2 by default, f = 4 gives half.
    f = lbf.FlashModel(3000.0, 10.0, 1e3, rise_s=0.0)
    kw = dict(distance_m=4e7, aperture_m2=2e-3, tau_opt=0.8)
    expected = 10.0 * lbf.photon_exitance_band(3000.0, lbf.J) * 2e-3 * 0.8 / (2 * np.pi * 4e7 ** 2)
    assert f.band_rate(0.0, lbf.J, **kw) == pytest.approx(expected, rel=1e-6)
    assert f.band_rate(0.0, lbf.J, anisotropy_f=4.0, **kw) == pytest.approx(expected / 2, rel=1e-6)


def test_no_light_before_onset():
    f = lbf.FlashModel(3000.0, 10.0, 2e-4)
    E = lbf.electrons_per_frame(f, lbf.J, [-0.1], 0.03, distance_m=4e7, aperture_m2=2e-3)
    assert E[0] == 0.0


# ---------------------------------------------------------------- geometry

def _random_scene(rng):
    """Spacecraft ~40,000 km from the Moon, camera pointed near a visible flash."""
    lat, lon = rng.uniform(-60, 60), rng.uniform(-180, 180)
    X_P = lbf.lat_lon_to_moon_xyz(lat, lon)
    PN = geo.mrp_to_dcm(rng.normal(size=3) * 0.3)           # some Moon orientation
    up = X_P / np.linalg.norm(X_P)
    r_P = X_P + up * 4e4 + rng.normal(size=3) * 3e3          # above the flash
    r_N_m = PN.T @ r_P * 1000.0
    # attitude: camera +z toward the Moon centre, then a small random tilt
    z = -r_P / np.linalg.norm(r_P)
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    CP = np.vstack([x, y, z])                                # [CP]: Moon-fixed -> camera
    sigma_CB = np.array([0.01, -0.02, 0.005])
    CB = geo.mrp_to_dcm(sigma_CB)
    BN = CB.T @ CP @ PN                                      # so that [CB][BN][PN]^T = [CP]
    q = _dcm_to_mrp(BN)
    return lat, lon, r_N_m, q, sigma_CB, PN


def _dcm_to_mrp(Cm):
    # Shepperd-free version good enough for test rotations (trace > -1)
    tr = np.trace(Cm)
    zeta = np.sqrt(tr + 1.0)
    return np.array([Cm[1, 2] - Cm[2, 1], Cm[2, 0] - Cm[0, 2], Cm[0, 1] - Cm[1, 0]]) / (zeta * (zeta + 2.0))


def test_mrp_helper_roundtrip():
    s = np.array([0.1, -0.2, 0.05])
    assert np.allclose(_dcm_to_mrp(geo.mrp_to_dcm(s)), s, atol=1e-12)


def test_projection_is_inverse_of_method_a():
    rng = np.random.default_rng(1)
    res = [1024, 1024]
    cam = geo.camera_from_config(np.radians(10.0), res)
    for _ in range(50):
        lat, lon, r_N_m, sBN, sCB, PN = _random_scene(rng)
        p = lbf.flash_to_pixel(lat, lon, cam, res, r_N_m, sBN, sCB, PN)
        assert p["visible"]
        back = geo.method_a(p["u"], p["v"], cam, r_N_m, sBN, sCB, PN)
        assert back is not None
        assert back[0] == pytest.approx(lat, abs=1e-6)
        assert ((back[1] - lon + 180) % 360 - 180) == pytest.approx(0.0, abs=1e-6)


def test_far_side_flash_is_not_visible():
    rng = np.random.default_rng(2)
    res = [1024, 1024]
    cam = geo.camera_from_config(np.radians(10.0), res)
    lat, lon, r_N_m, sBN, sCB, PN = _random_scene(rng)
    p = lbf.flash_to_pixel(-lat, lon + 180.0, cam, res, r_N_m, sBN, sCB, PN)
    assert not p["visible"] and p["cos_emission"] < 0


# ---------------------------------------------------------------- brightness and injection

def test_peak_magnitude_round_trip():
    # Area from an I magnitude, then the flux that area sends to Earth gives the magnitude back.
    T0, m = 3000.0, 9.0
    A = lbf.area_for_peak_mag_I(m, T0)
    f_obs = np.pi * lbf.planck_B(lbf.LAMBDA_I_M, T0) * A / (2 * np.pi * lbf.EARTH_MOON_M ** 2)  # W m^-3
    m_back = -2.5 * np.log10(f_obs * 1e-6 / lbf.F0_I_W_M2_UM)
    assert m_back == pytest.approx(m, abs=1e-9)
    assert 0.01 < A < 100.0                     # same order as Yanagisawa 2025's areas (0.2-80 m^2)
    assert lbf.area_for_peak_mag_I(m - 2.5, T0) == pytest.approx(10 * A)


def test_frame_injection_matches_parts_1_and_2():
    rng = np.random.default_rng(3)
    res = [1024, 1024]
    cam = geo.camera_from_config(np.radians(10.0), res)
    lat, lon, r_N_m, sBN, sCB, PN = _random_scene(rng)
    flash = lbf.FlashModel(3000.0, 2.0, lbf.diameter_for_dm100(3000.0, 3.16))
    ap, texp, onset = 2e-3, 1 / 30, 100.0
    args = (cam, res, r_N_m, sBN, sCB, PN, ap)
    off = lbf.frame_injection(flash, onset, lat, lon, onset - 0.001, texp, *args)
    assert not off["active"] and off["electrons"] == [0.0, 0.0, 0.0]
    on = lbf.frame_injection(flash, onset, lat, lon, onset + 0.02, texp, *args)
    p = lbf.flash_to_pixel(lat, lon, cam, res, r_N_m, sBN, sCB, PN)
    assert on["active"] and on["u"] == pytest.approx(p["u"]) and on["v"] == pytest.approx(p["v"])
    E_vis = lbf.electrons_per_frame(flash, lbf.VIS, [0.02 - texp], texp, p["range_km"] * 1e3, ap)[0]
    assert on["electrons"][0] == pytest.approx(E_vis) and E_vis > 0
    late = lbf.frame_injection(flash, onset, lat, lon, onset + 2.0, texp, *args)
    assert not late["active"]


# ---- Part 4: one detector per band ----------------------------------------

def test_add_band_detectors_copies_settings_and_sets_inputs(monkeypatch, tmp_path):
    """Each band detector copies the 8-bit detector's settings, reads its own
    channel of bandImageOutMsg, uses inputScale = 11/176, and its results are
    written in the impact_flash_new.csv format."""
    import sys, types
    from lif_band_flash import add_band_detectors, write_band_detector_csvs, _DETECTOR_SETTINGS

    class Rec:
        def times(self): return [1e9, 2e9]
        valid = [0, 1]
        circlesCenters = [[0.0] * 20, [10.0, 20.0] + [0.0] * 18]
        circlesRadii = [[0.0] * 10, [1.5] + [0.0] * 9]

    class Msg:
        def __init__(self): self.sub = None
        def subscribeTo(self, m): self.sub = m
        def recorder(self): return Rec()

    class Det:
        def __init__(self):
            self.imageInMsg = Msg(); self.opnavCirclesOutMsg = Msg()

    fake = types.ModuleType("impactFlashDetection"); fake.ImpactFlashDetection = Det
    pkg = types.ModuleType("Basilisk.fswAlgorithms"); pkg.impactFlashDetection = fake
    monkeypatch.setitem(sys.modules, "Basilisk.fswAlgorithms", pkg)
    monkeypatch.setitem(sys.modules, "Basilisk.fswAlgorithms.impactFlashDetection", fake)
    if "Basilisk" not in sys.modules:
        monkeypatch.setitem(sys.modules, "Basilisk", types.ModuleType("Basilisk"))
    monkeypatch.setattr(sys.modules["Basilisk"], "fswAlgorithms", pkg, raising=False)

    ref = types.SimpleNamespace(**{n: k + 0.5 for k, n in enumerate(_DETECTOR_SETTINGS)})
    cam = types.SimpleNamespace(bandImageOutMsg="BANDMSG", electronsPerDN=176.0,
                                bandGainElectronsPerDN=[11.0, 11.0, 11.0])
    added = []
    sim = types.SimpleNamespace(AddModelToTask=lambda task, m, p: added.append((task, p)))
    dets = add_band_detectors(sim, types.SimpleNamespace(impactFlashDetection=ref),
                              types.SimpleNamespace(cameraMod=cam))
    assert list(dets) == ["VIS", "NIR", "J"]
    for i, (det, _) in enumerate(dets.values()):
        assert det.inputChannel == i
        assert det.inputScale == pytest.approx(11.0 / 176.0)
        assert det.imageInMsg.sub == "BANDMSG"
        for n in _DETECTOR_SETTINGS:
            assert getattr(det, n) == getattr(ref, n)
    assert added.count(("flashDetectionTask", 13)) == 3
    names = write_band_detector_csvs(dets, folder=str(tmp_path))
    assert names == ["impact_flash_VIS16.csv", "impact_flash_NIR16.csv", "impact_flash_J16.csv"]
    lines = (tmp_path / "impact_flash_J16.csv").read_text().splitlines()
    assert lines[0] == "time_s,valid,x,y,radius" and len(lines) == 3
    row = [float(x) for x in lines[2].split(",")]
    assert row == [2.0, 1.0, 10.0, 20.0, 1.5]


def test_band_overrides_qe_and_read_noise():
    """BAND_QE / BAND_READ_NOISE set the QE of the study bands and the camera's
    read noise; one value applies to all three bands."""
    import types
    from lif_band_flash import apply_band_overrides, STUDY_BANDS
    saved = [b.qe for b in STUDY_BANDS]
    try:
        cam = types.SimpleNamespace(bandReadNoiseElectrons=[7, 7, 50])
        out = apply_band_overrides(cam, {}, env={"BAND_QE": "0.8", "BAND_READ_NOISE": "7"})
        assert [b.qe for b in STUDY_BANDS] == [0.8, 0.8, 0.8]
        assert cam.bandReadNoiseElectrons == [7.0, 7.0, 7.0]
        assert out == {"qe": [0.8, 0.8, 0.8], "read_noise": [7.0, 7.0, 7.0]}
        apply_band_overrides(cam, {"bandQE": "0.7,0.5,0.6"}, env={})
        assert [b.qe for b in STUDY_BANDS] == [0.7, 0.5, 0.6]
        assert apply_band_overrides(cam, {}, env={}) == {}
        with pytest.raises(ValueError):
            apply_band_overrides(cam, {}, env={"BAND_QE": "0.8,0.8"})
    finally:
        for b, q in zip(STUDY_BANDS, saved):
            b.qe = q


def test_band_overrides_vis_range_background_stray():
    """BAND_VIS_RANGE moves the VIS edges (more flash electrons for a wider band);
    BAND_BG_SCALE and BAND_STRAY set the camera's background scale and stray light."""
    import types
    from lif_band_flash import apply_band_overrides, STUDY_BANDS, photon_exitance_band
    vis = STUDY_BANDS[0]
    saved = (vis.lo_nm, vis.hi_nm)
    try:
        before = photon_exitance_band(3000.0, vis)
        cam = types.SimpleNamespace(bandBackgroundScale=[1, 1, 1], bandDarkElectrons=[300, 300, 300])
        out = apply_band_overrides(cam, {}, env={"BAND_VIS_RANGE": "400,800",
                                                 "BAND_BG_SCALE": "2.4,1,1",
                                                 "BAND_STRAY": "720,300,300"})
        assert (vis.lo_nm, vis.hi_nm) == (400.0, 800.0)
        assert cam.bandBackgroundScale == [2.4, 1.0, 1.0]
        assert cam.bandDarkElectrons == [720.0, 300.0, 300.0]
        assert out["vis_range_nm"] == [400.0, 800.0]
        ratio = photon_exitance_band(3000.0, vis) / before
        assert 1.4 < ratio < 1.7          # ~1.54 at 3000 K
        with pytest.raises(ValueError):
            apply_band_overrides(cam, {}, env={"BAND_VIS_RANGE": "800,400"})
    finally:
        vis.lo_nm, vis.hi_nm = saved


def test_draw_T0_fixed_and_sampled():
    """Without BAND_T0_RANGE the config's T0 is used; with it, T0 is drawn in the
    range, the same for the same case, different between cases, and gives the fade."""
    from lif_band_flash import draw_T0, diameter_for_dm100
    assert draw_T0({"T0": 3200.0}, env={}) == (3200.0, "fixed")
    assert draw_T0({}, env={})[0] == 3000.0
    env = {"BAND_T0_RANGE": "2000,4500"}
    vals = [draw_T0({"noiseSeed": 4800000 + i, "dm100Mag": 4.11}, env=env)[0] for i in range(20)]
    assert all(2000.0 <= v <= 4500.0 for v in vals)
    assert len(set(round(v, 6) for v in vals)) == 20
    assert draw_T0({"noiseSeed": 4800003, "dm100Mag": 4.11}, env=env)[0] == vals[3]
    for v in vals[:5]:
        diameter_for_dm100(v, 4.11)       # must not raise
