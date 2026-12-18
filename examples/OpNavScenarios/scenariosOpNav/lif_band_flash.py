#
#  LIF band flash: a lunar impact flash as seen by a multi-band camera
#  (VIS, NIR and J), for injecting the flash in the camera module instead of
#  rendering it in Vizard.
#
#  Part 1 - photometry: how many electrons the flash puts in each band, frame by frame.
#      A flash is hot ejecta that cools. Its temperature falls with time, so it fades
#      faster at short wavelengths (VIS) than at long ones (J). One cooling law plus
#      Planck's law per band gives all three light curves from the same physics.
#  Part 2 - geometry: where the flash lands in the camera image (lat/lon -> pixel).
#      The forward version of lif_geolocator.method_a, with the same frames and
#      camera model, so the two are exact inverses.
#
#  Plain numpy, testable without Basilisk (see test_lif_band_flash.py).
#  Units: SI inside Part 1 (m, s, K), km inside Part 2 (as lif_geolocator), pixels
#  for image coordinates, degrees for latitude / longitude.
#
#  ASSUMPTIONS TO REPLACE WITH REAL DATA (marked "ASSUMED" below):
#    - band edges are top-hat filters (no filter curves yet)
#    - one constant quantum efficiency per band (no QE curves yet)
#    - optics transmission 0.8
#    - the flash has constant area after the rise and radiates with anisotropy
#      factor f = 2 (isotropic into the hemisphere, the usual LIF convention)
#
import numpy as np

# numpy >= 2.0 renamed trapz to trapezoid
_trapz = getattr(np, "trapezoid", None) or np.trapz

from lif_geolocator import (Camera, R_MOON_KM, camera_from_config, camera_to_moon,
                            mrp_to_dcm)

# =============================================================================
# PART 1 - PHOTOMETRY
# =============================================================================

H = 6.62607015e-34       # Planck constant [J s]
C = 2.99792458e8         # speed of light [m/s]
K_B = 1.380649e-23       # Boltzmann constant [J/K]
SIGMA_SB = 5.670374e-8   # Stefan-Boltzmann constant [W m^-2 K^-4]


class Band:
    """A camera band: top-hat filter [lo_nm, hi_nm] and a constant quantum efficiency."""

    def __init__(self, name, lo_nm, hi_nm, qe):
        self.name, self.lo_nm, self.hi_nm, self.qe = name, lo_nm, hi_nm, qe

    def __repr__(self):
        return f"Band({self.name}, {self.lo_nm}-{self.hi_nm} nm, QE {self.qe})"


# The three study bands. VIS and NIR edges from the CIS120 camera document;
# J roughly the MKO J band. QE values are ASSUMED placeholders: a back-illuminated
# silicon CMOS loses sensitivity toward 950 nm, an InGaAs sensor is efficient in J.
VIS = Band("VIS", 650.0, 800.0, qe=0.80)
NIR = Band("NIR", 850.0, 950.0, qe=0.40)
J = Band("J", 1170.0, 1330.0, qe=0.80)
STUDY_BANDS = (VIS, NIR, J)

# NELIOTA's I band (Avdellidou & Vaubaillon 2019: 700-950 nm through the whole
# setup). Used only to calibrate the cooling rate to NELIOTA's measured fades.
NELIOTA_I = Band("NELIOTA_I", 700.0, 950.0, qe=1.0)


def photon_exitance_band(T, band, n_lambda=200):
    r"""Photons per second per m^2 of a blackbody surface at T that land in a band.

    Planck's law as photon spectral exitance (photons s^-1 m^-2 m^-1), i.e. the energy
    exitance pi B_lambda divided by the photon energy hc/lambda:

        M_p(lambda, T) = 2 pi c / lambda^4  /  (exp(hc / (lambda k T)) - 1)

    integrated over the band and weighted by the quantum efficiency:

        Phi_b(T) = QE_b * integral_{lo}^{hi} M_p(lambda, T) d lambda     [e- s^-1 m^-2]

    :param T: temperature [K], scalar or array
    :return: Phi_b with the shape of T
    """
    T = np.asarray(T, float)
    lam = np.linspace(band.lo_nm, band.hi_nm, n_lambda) * 1e-9            # [m]
    x = H * C / (lam[:, None] * K_B * np.maximum(T.reshape(1, -1), 1.0))
    M_p = 2.0 * np.pi * C / lam[:, None] ** 4 / np.expm1(x)
    return band.qe * _trapz(M_p, lam, axis=0).reshape(T.shape)


def droplet_temperature(t, T0, diameter_m, rho=2400.0, c_p=1300.0, emissivity=1.0):
    r"""Temperature of hot ejecta droplets cooling by their own radiation.

    A sphere of diameter d loses energy only by thermal radiation (no conduction in
    vacuum, uniform temperature inside):

        rho c_p (pi d^3 / 6) dT/dt = - eps sigma (pi d^2) T^4
        dT/dt = - a T^4 ,   a = 6 eps sigma / (rho c_p d)

    which integrates to (Bouley et al. 2012, Eq. 14; used by Yanagisawa et al. 2025):

        T(t) = T0 (1 + 3 a T0^3 t)^(-1/3)

    Small droplets cool fast, large ones slowly; d is the one knob that sets how
    quickly the flash fades. Default density and heat capacity follow
    Yanagisawa et al. (2025).

    :param t: time since the peak [s] (t < 0 gives T0)
    :param diameter_m: droplet diameter [m]
    """
    a = 6.0 * emissivity * SIGMA_SB / (rho * c_p * diameter_m)
    t = np.maximum(np.asarray(t, float), 0.0)
    return T0 * (1.0 + 3.0 * a * T0 ** 3 * t) ** (-1.0 / 3.0)


class FlashModel:
    r"""One lunar impact flash: temperature history and emitting area.

    Light curve in band b, as the electron rate at the camera:

        N_b(t) = A(t) * Phi_b(T(t)) * A_ap * tau_opt / (f * pi * d^2)       [e- / s]

    This is NELIOTA's blackbody flash model (Liakos et al. 2020, A&A 633, A112,
    Eqs. 8-10) written in photons per band instead of W m^-2 um^-1:

        Eq. 9:   F_lambda = (1/2) pi B(lambda, T)       half-sphere emitter of radius R
        Eq. 10:  f_lambda f_a pi d^2 = F_lambda 2 pi R^2

    so the observed flux is f_lambda = pi B * (pi R^2) / (f_a pi d^2). With
    pi B -> M_p (photon exitance, photon_exitance_band) and A = pi R^2:

        observed photon flux = A Phi_b / (f pi d^2),  times A_ap tau_opt for electrons.

    A is therefore the radiating source's cross-section seen from the camera (pi R^2
    for NELIOTA's half sphere; Yanagisawa et al. 2025 define it the same way).
    f is the anisotropy factor: f = 2 for light emitted from the lunar surface into
    the hemisphere above it, f = 4 for light emitted high above the surface
    (Madiedo et al. 2015, PSS 111, MIDAS, Eq. 3; Liakos et al. 2020, Eq. 10).
    f = 2 is the usual choice and the default here.

    Time axis: t = 0 at flash onset. The area rises linearly to A over rise_s (the
    same 0.01 s rise as the Vizard flash), the temperature stays at T0 during the rise
    and cools after it (droplet_temperature).
    """

    def __init__(self, T0, area_m2, diameter_m, rise_s=0.01):
        self.T0, self.area_m2, self.diameter_m, self.rise_s = T0, area_m2, diameter_m, rise_s

    def temperature(self, t):
        return droplet_temperature(np.asarray(t, float) - self.rise_s, self.T0, self.diameter_m)

    def area(self, t):
        t = np.asarray(t, float)
        if self.rise_s <= 0:
            return np.where(t >= 0, self.area_m2, 0.0)
        return self.area_m2 * np.clip(t / self.rise_s, 0.0, 1.0)

    def band_rate(self, t, band, distance_m, aperture_m2, tau_opt=0.8, anisotropy_f=2.0):
        """Electron rate N_b(t) in one band at the camera [e- / s]. tau_opt is ASSUMED."""
        t = np.asarray(t, float)
        phi = photon_exitance_band(self.temperature(t), band)
        return (self.area(t) * phi * aperture_m2 * tau_opt
                / (anisotropy_f * np.pi * distance_m ** 2))

    def band_magnitude_drop(self, band, dt_after_peak=0.1):
        """Magnitude drop in a band dt_after_peak seconds after the peak (the end of the rise)."""
        t_pk = self.rise_s
        ratio = (photon_exitance_band(self.temperature(t_pk), band)
                 / photon_exitance_band(self.temperature(t_pk + dt_after_peak), band))
        return float(2.5 * np.log10(ratio))


def diameter_for_dm100(T0, dm100_mag, band=NELIOTA_I, bracket=(1e-6, 1e-1)):
    r"""Droplet diameter that makes the flash drop dm100_mag in `band` 100 ms after peak.

    NELIOTA measured the I-band drop 100 ms after peak (Liakos et al. 2024, Fig. 15),
    so calibrating the cooling here keeps the flash durations the simulation already
    uses. The other bands then follow from the physics. Area is constant after the
    rise, so the drop comes from cooling alone. Bisection in log(d): larger droplets
    cool more slowly and drop less.
    """
    def drop(d):
        return FlashModel(T0, 1.0, d, rise_s=0.0).band_magnitude_drop(band, 0.1)

    lo, hi = np.log(bracket[0]), np.log(bracket[1])
    if not (drop(np.exp(hi)) < dm100_mag < drop(np.exp(lo))):
        raise ValueError(f"dm100 = {dm100_mag} mag is outside what T0 = {T0} K can give "
                         f"({drop(np.exp(hi)):.2f}-{drop(np.exp(lo)):.2f} mag)")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if drop(np.exp(mid)) > dm100_mag:
            lo = mid          # fades too fast -> bigger droplets
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))


def electrons_per_frame(flash, band, frame_starts_s, exposure_s, distance_m, aperture_m2,
                        tau_opt=0.8, anisotropy_f=2.0, step_s=1e-4):
    r"""Electrons the flash puts in one band during each exposure.

    A real camera integrates the light over the exposure, it does not sample one
    instant (Swift et al. 2008, Eq. 6):

        E_b[k] = integral_{t_k}^{t_k + t_exp} N_b(t) dt

    :param frame_starts_s: exposure start times relative to flash onset [s]
    :return: array of E_b [e-], one per frame
    """
    out = []
    for t_k in np.atleast_1d(np.asarray(frame_starts_s, float)):
        n = max(int(np.ceil(exposure_s / step_s)), 2) + 1
        t = np.linspace(t_k, t_k + exposure_s, n)
        out.append(_trapz(flash.band_rate(t, band, distance_m, aperture_m2,
                                            tau_opt, anisotropy_f), t))
    return np.array(out)


# =============================================================================
# PART 2 - GEOMETRY: where the flash lands in the image
# =============================================================================

def lat_lon_to_moon_xyz(lat_deg, lon_deg, R=R_MOON_KM):
    """Selenographic lat/lon -> point on the Moon's sphere, Moon-fixed (IAU_MOON) [km].
    Inverse of lif_geolocator.xyz_to_lat_lon_h on the sphere."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    return R * np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def flash_to_pixel(lat_deg, lon_deg, cam, resolution, r_BN_N_m, sigma_BN, sigma_CB,
                   J20002Pfix, R=R_MOON_KM):
    r"""Where a flash at (lat, lon) appears in the camera image this frame.

    The forward version of lif_geolocator.method_a, with the same frames:

        X_P  = point on the Moon (Moon-fixed)              lat_lon_to_moon_xyz
        r_P  = [PN] r_BN_N / 1000                          spacecraft, Moon-fixed [km]
        d_P  = X_P - r_P                                   spacecraft -> flash
        d_C  = [PC]^T d_P                                  into camera axes
        u    = c_x + f x/z ,  v = c_y + f y/z              pinhole (+x right, +y down, +z boresight)

    Visible only if the flash faces the spacecraft, (r_P - X_P) . X_P > 0 (on a sphere
    that also means nothing blocks it), it is in front of the camera (z > 0) and it
    falls inside the image.

    :param resolution: [width, height] [px]
    :param r_BN_N_m: spacecraft position relative to the Moon centre, J2000 [m]
    :return: dict with u, v [px], visible (bool), range_km, cos_emission
             (cosine of the angle between the local vertical and the line of sight)
    """
    PN = np.asarray(J20002Pfix, float).reshape(3, 3)
    X_P = lat_lon_to_moon_xyz(lat_deg, lon_deg, R)
    r_P = PN @ np.asarray(r_BN_N_m, float) / 1000.0
    to_sc = r_P - X_P
    rng_km = float(np.linalg.norm(to_sc))
    cos_e = float(to_sc @ X_P / (rng_km * np.linalg.norm(X_P)))
    d_C = camera_to_moon(sigma_BN, sigma_CB, PN).T @ (X_P - r_P)
    out = {"u": np.nan, "v": np.nan, "visible": False, "range_km": rng_km,
           "cos_emission": cos_e}
    if cos_e <= 0.0 or d_C[2] <= 0.0:
        return out
    u = cam.cx + cam.f * d_C[0] / d_C[2]
    v = cam.cy + cam.f * d_C[1] / d_C[2]
    w, h = int(resolution[0]), int(resolution[1])
    out.update(u=float(u), v=float(v),
               visible=bool(-0.5 <= u <= w - 0.5 and -0.5 <= v <= h - 0.5))
    return out


# =============================================================================
# PART 3 - BRIGHTNESS FROM A MAGNITUDE, AND THE INJECTOR MODULE
# =============================================================================

# NELIOTA I band: absolute flux of a magnitude-0 source and effective wavelength
# (Liakos et al. 2020, A&A 633, A112, Eq. 7: f_I = 1.13e-8 * 10^(-m_I/2.5) W m^-2 um^-1;
# I-band peak transmission 798 nm, Avdellidou & Vaubaillon 2019).
F0_I_W_M2_UM = 1.13e-8
LAMBDA_I_M = 798e-9
EARTH_MOON_M = 3.844e8


def planck_B(lam_m, T):
    """Planck spectral radiance B_lambda(T) [W m^-3 sr^-1] (Liakos et al. 2020, Eq. 8)."""
    return 2 * H * C ** 2 / lam_m ** 5 / np.expm1(H * C / (lam_m * K_B * T))


def area_for_peak_mag_I(mag_I, T0, distance_m=EARTH_MOON_M, anisotropy_f=2.0):
    r"""Source cross-section A [m^2] of a flash whose peak, seen from Earth, has I magnitude mag_I.

    Inverts NELIOTA's flash model (Liakos et al. 2020, Eqs. 7, 9, 10):

        f_I = 1.13e-8 * 10^(-m_I / 2.5)       [W m^-2 um^-1]   observed at Earth
        f_I f pi d^2 = F_lambda 2 pi R^2 = pi B(lambda_I, T0) * A ,   A = pi R^2

        A = f_I f pi d^2 / (pi B(lambda_I, T0))

    This lets the simulation set a flash by the brightness NELIOTA would have measured
    (validated flashes are roughly m_I 6-11), and then put the same flash at any range.
    """
    f_I = F0_I_W_M2_UM * 10 ** (-mag_I / 2.5) * 1e6          # [W m^-2 m^-1]
    return f_I * anisotropy_f * np.pi * distance_m ** 2 / (np.pi * planck_B(LAMBDA_I_M, T0))


def frame_injection(flash, onset_s, lat_deg, lon_deg, t_frame_end_s, exposure_s,
                    cam, resolution, r_BN_N_m, sigma_BN, sigma_CB, J20002Pfix,
                    aperture_m2, bands=STUDY_BANDS, tau_opt=0.8, anisotropy_f=2.0,
                    max_duration_s=1.0):
    r"""What the camera module should inject for one frame.

    The exposure is [t_frame_end - exposure, t_frame_end] (the image time ends it).
    Position: flash_to_pixel with the true geometry. Electrons: electrons_per_frame at
    the true range. Inactive before onset, after max_duration_s, or when not visible.

    :return: dict(active, u, v, electrons (one per band), range_km)
    """
    t0 = t_frame_end_s - exposure_s - onset_s           # exposure start, from onset
    out = {"active": False, "u": np.nan, "v": np.nan,
           "electrons": [0.0] * len(bands), "range_km": np.nan}
    if t_frame_end_s <= onset_s or t0 > max_duration_s:
        return out
    p = flash_to_pixel(lat_deg, lon_deg, cam, resolution, r_BN_N_m, sigma_BN, sigma_CB,
                       J20002Pfix)
    out.update(u=p["u"], v=p["v"], range_km=p["range_km"])
    if not p["visible"]:
        return out
    d_m = p["range_km"] * 1000.0
    out["electrons"] = [float(electrons_per_frame(flash, b, [t0], exposure_s, d_m, aperture_m2,
                                                  tau_opt, anisotropy_f)[0]) for b in bands]
    out["active"] = True
    return out


try:
    from Basilisk.architecture import sysModel, messaging
    _SysModel = sysModel.SysModel
except ImportError:  # Parts 1-3's maths can be tested without Basilisk
    sysModel = messaging = None
    _SysModel = object


class FlashInjector(_SysModel):
    r"""Tells the camera module (bandMode = 1) where the flash is and how bright it is
    in each band, every camera frame.

    Add it to the camera's task with a HIGHER priority than the camera (camera 99 ->
    injector 100), so it runs just before the camera. Switch the Vizard flash off
    (peakIntensity 0), or the flash is counted twice.

    Inputs (subscribe in the scenario):
      scStateInMsg    SCStatesMsg          scObject.scStateOutMsg   (true position and attitude)
      moonStateInMsg  SpicePlanetStateMsg  spiceObject.planetStateOutMsgs[moon]
    Camera: pass the camera module itself as `camera`; its fieldOfView, resolution and
    sigma_CB are read, and flashActive / flashU / flashV / flashElectrons are written.

    Flash settings: onset_s, lat_deg, lon_deg, T0_K, dm100_mag (NELIOTA I-band fade),
    and the brightness as area_m2 or peak_mag_I (I magnitude seen from Earth).
    Camera settings: exposure_s, aperture_m2 (CIS120 case: pi * 0.0254^2), tau_opt,
    anisotropy_f, rise_s. Rows of what was injected are kept in self.rows.
    """

    def __init__(self, camera):
        super().__init__()
        self.ModelTag = "flashInjector"
        self.camera = camera
        if messaging is not None:
            self.scStateInMsg = messaging.SCStatesMsgReader()
            self.moonStateInMsg = messaging.SpicePlanetStateMsgReader()
        self.onset_s = None
        self.lat_deg = None
        self.lon_deg = None
        self.T0_K = 3000.0
        self.dm100_mag = 3.16
        self.area_m2 = None
        self.peak_mag_I = None
        self.rise_s = 0.01
        self.exposure_s = 1.0 / 30.0
        self.aperture_m2 = np.pi * 0.0254 ** 2
        self.tau_opt = 0.8
        self.anisotropy_f = 2.0
        self.verbose = False
        self.rows = []
        self.flash = None

    def Reset(self, CurrentSimNanos):
        if None in (self.onset_s, self.lat_deg, self.lon_deg):
            raise ValueError("FlashInjector: set onset_s, lat_deg and lon_deg")
        area = self.area_m2
        if area is None:
            if self.peak_mag_I is None:
                raise ValueError("FlashInjector: set area_m2 or peak_mag_I")
            area = float(area_for_peak_mag_I(self.peak_mag_I, self.T0_K,
                                             anisotropy_f=self.anisotropy_f))
        d = diameter_for_dm100(self.T0_K, self.dm100_mag)
        self.flash = FlashModel(self.T0_K, area, d, self.rise_s)
        self.rows = []
        self.camera.flashActive = 0

    def UpdateState(self, CurrentSimNanos):
        cam = self.camera
        sc = self.scStateInMsg()
        moon = self.moonStateInMsg()
        r_rel = np.asarray(sc.r_BN_N, float) - np.asarray(moon.PositionVector, float)
        res = [int(cam.resolution[0]), int(cam.resolution[1])]
        inj = frame_injection(self.flash, self.onset_s, self.lat_deg, self.lon_deg,
                              CurrentSimNanos * 1e-9, self.exposure_s,
                              camera_from_config(cam.fieldOfView, res), res, r_rel,
                              list(sc.sigma_BN), list(cam.sigma_CB),
                              np.array(moon.J20002Pfix, float).reshape(3, 3),
                              self.aperture_m2, STUDY_BANDS, self.tau_opt, self.anisotropy_f)
        cam.flashActive = 1 if inj["active"] else 0
        if inj["active"]:
            cam.flashU, cam.flashV = inj["u"], inj["v"]
            cam.flashElectrons = inj["electrons"]
            row = dict(time_s=CurrentSimNanos * 1e-9, u_px=inj["u"], v_px=inj["v"],
                       range_km=inj["range_km"], T0_K=self.T0_K, dm100_mag=self.dm100_mag,
                       **{f"E_{b.name}": e for b, e in zip(STUDY_BANDS, inj["electrons"])})
            self.rows.append(row)
            if self.verbose:
                print("flash injected:", row)


def _three(text, what):
    vals = [float(x) for x in str(text).replace(" ", "").split(",")]
    if len(vals) == 1:
        vals *= 3
    if len(vals) != 3:
        raise ValueError(f"{what}: give one value or three (VIS,NIR,J), got {text!r}")
    return vals


def apply_band_overrides(cam, flash_cfg=None, env=None, verbose=False):
    r"""Per-run band settings, from the flash config or the environment:
        bandQE / BAND_QE                  QE of VIS, NIR, J, e.g. "0.8" or "0.8,0.4,0.8"
        bandReadNoise / BAND_READ_NOISE   read noise [e-] of VIS, NIR, J, e.g. "7"
        bandVisRange / BAND_VIS_RANGE     VIS band edges [nm], e.g. "400,800" (default 650,800)
        bandBackgroundScale / BAND_BG_SCALE  Moon background per band vs the render, e.g. "2.4,1,1"
        bandStray / BAND_STRAY            dark + stray light [e-/pixel/frame], e.g. "720,300,300"
    One value applies to all three bands. QE changes the flash electrons only
    (the background is the same Vizard image in every band). Returns what was set."""
    import os
    env = os.environ if env is None else env
    cfg = flash_cfg or {}
    out = {}
    qe = cfg.get("bandQE", env.get("BAND_QE"))
    if qe not in (None, ""):
        for band, v in zip(STUDY_BANDS, _three(qe, "BAND_QE")):
            band.qe = v
        out["qe"] = [b.qe for b in STUDY_BANDS]
    rn = cfg.get("bandReadNoise", env.get("BAND_READ_NOISE"))
    if rn not in (None, ""):
        vals = _three(rn, "BAND_READ_NOISE")
        cam.bandReadNoiseElectrons = vals
        out["read_noise"] = vals
    vr = cfg.get("bandVisRange", env.get("BAND_VIS_RANGE"))
    if vr not in (None, ""):
        lo, hi = (float(x) for x in str(vr).split(","))
        if not 0 < lo < hi:
            raise ValueError(f"BAND_VIS_RANGE must be 'lo,hi' in nm, got {vr!r}")
        STUDY_BANDS[0].lo_nm, STUDY_BANDS[0].hi_nm = lo, hi
        out["vis_range_nm"] = [lo, hi]
    bg = cfg.get("bandBackgroundScale", env.get("BAND_BG_SCALE"))
    if bg not in (None, ""):
        vals = _three(bg, "BAND_BG_SCALE")
        cam.bandBackgroundScale = vals
        out["background_scale"] = vals
    st = cfg.get("bandStray", env.get("BAND_STRAY"))
    if st not in (None, ""):
        vals = _three(st, "BAND_STRAY")
        cam.bandDarkElectrons = vals
        out["stray_electrons"] = vals
    if verbose and out:
        print("BAND_MODE overrides:", out)
    return out


T0_RANGE_LIAKOS2024 = (2000.0, 4500.0)   # 85 % of NELIOTA peak temperatures (Liakos et al. 2024)


def draw_T0(flash_cfg, env=None):
    r"""Peak temperature T0 [K] for one flash, and where it came from.

    If BAND_T0_RANGE is set ("2000,4500"), T0 is drawn uniformly in that range,
    with a random generator seeded from the case's noiseSeed (else its start time),
    so the same case always gets the same T0. A draw whose T0 cannot give the
    case's NELIOTA fade dm100Mag is drawn again (up to 100 times). Otherwise the
    config's T0 is used (default 3000 K). Returns (T0, source text)."""
    import os
    env = os.environ if env is None else env
    rng_text = env.get("BAND_T0_RANGE", "")
    if not rng_text:
        return float(flash_cfg.get("T0", 3000.0)), "fixed"
    lo, hi = (float(x) for x in rng_text.replace(" ", "").split(","))
    seed = int(flash_cfg.get("noiseSeed", round(float(flash_cfg.get("startTime", 0.0)) * 1000)))
    rng = np.random.default_rng([seed, 1729])
    dm100 = float(flash_cfg.get("dm100Mag", 3.16))
    for _ in range(100):
        T0 = float(rng.uniform(lo, hi))
        try:
            diameter_for_dm100(T0, dm100)
            return T0, f"uniform {lo:.0f}-{hi:.0f} K"
        except ValueError:
            continue
    raise ValueError(f"no T0 in {lo}-{hi} K gives dm100 = {dm100} mag")


def setup_band_camera(SimBase, dyn, flash_cfg, camera=None, priority=100, verbose=False):
    r"""Switch the scenario's camera to bandMode and add a FlashInjector for one flash.

    Call after the dynamics model is built (e.g. in the scenario, after SetCamera):

        inj = setup_band_camera(TheScenario, TheScenario.get_DynModel(), flash_cfg)

    flash_cfg is the same dict that run_flash_cases.py writes for Vizard (startTime,
    riseTime, centerU, centerV, dm100Mag), plus the new keys:
        T0        [K]   peak temperature (default 3000)
        peakMagI  [mag] peak I magnitude seen from Earth (NELIOTA scale), or
        areaM2    [m^2] source cross-section
        exposure  [s]   exposure time (default: the camera frame interval)
    Set peakIntensity = 0 in the Vizard config of these runs, so Vizard draws no flash.
    """
    cam = camera if camera is not None else dyn.cameraMod
    cam.bandMode = 1
    apply_band_overrides(cam, flash_cfg, verbose=verbose)
    inj = FlashInjector(cam)
    inj.onset_s = float(flash_cfg["startTime"])
    inj.lat_deg = (float(flash_cfg["centerV"]) - 0.5) * 180.0      # same as run_flash_cases.uv_to_latlon
    inj.lon_deg = (float(flash_cfg["centerU"]) - 0.5) * 360.0
    inj.rise_s = float(flash_cfg.get("riseTime", 0.01))
    inj.T0_K, t0_source = draw_T0(flash_cfg)
    flash_cfg["T0"] = inj.T0_K            # so the scenario's printout shows the T0 used
    if verbose:
        print(f"BAND_MODE: T0 = {inj.T0_K:.0f} K ({t0_source}), dm100 = {float(flash_cfg.get('dm100Mag', 3.16)):.2f} mag")
    inj.dm100_mag = float(flash_cfg.get("dm100Mag", 3.16))
    inj.peak_mag_I = flash_cfg.get("peakMagI")
    inj.area_m2 = flash_cfg.get("areaM2")
    inj.exposure_s = float(flash_cfg.get("exposure", dyn.cameraRate))
    inj.verbose = verbose
    inj.scStateInMsg.subscribeTo(dyn.scObject.scStateOutMsg)
    inj.moonStateInMsg.subscribeTo(dyn.gravFactory.spiceObject.planetStateOutMsgs[dyn.moon])
    SimBase.AddModelToTask(dyn.taskCamera, inj, priority)     # runs before the camera (99)
    return inj


# ---------------------------------------------------------------------------
# Part 4. One impactFlashDetection per band, reading the 16-bit band image
# ---------------------------------------------------------------------------

BAND_DETECTOR_CSV = "impact_flash_{band}16.csv"    # impact_flash_VIS16.csv, ..._NIR16.csv, ..._J16.csv

# Settings copied from the scenario's own 8-bit detector, so that every detector
# runs with the same algorithm and thresholds and only the input differs.
_DETECTOR_SETTINGS = ("backgroundAlpha", "noiseBeta", "thresholdSigma", "highThresholdRatio",
                      "lowThresholdRatio", "warmupFrames", "minimumArea", "maximumArea",
                      "blurSize", "noiseSF", "kHigh", "kLow", "sigmaMin", "varianceWindow",
                      "sigmaDilate", "limbMargin", "discFraction", "minFlashFrames")


def add_band_detectors(SimBase, fsw, dyn, reference=None, task="flashDetectionTask", priority=13):
    r"""Add three impactFlashDetection modules, one per band, on the camera's
    16-bit bandImageOutMsg (channel 0 = VIS, 1 = NIR, 2 = J).

    Each copies the settings of the scenario's 8-bit detector (`reference`,
    default fsw.impactFlashDetection) and reads its band with
        inputChannel = band index
        inputScale   = bandGainElectronsPerDN / electronsPerDN   (11 / 176)
    so the image is in the same units as the 8-bit image (gray levels of
    176 e-) and sigmaMin, kHigh and kLow mean the same thing; only the 8-bit
    rounding is gone. Returns {band name: (detector, recorder)}; write their
    results with write_band_detector_csvs().
    """
    from Basilisk.fswAlgorithms import impactFlashDetection
    ref = reference if reference is not None else fsw.impactFlashDetection
    cam = dyn.cameraMod
    out = {}
    for i, band in enumerate(STUDY_BANDS):
        det = impactFlashDetection.ImpactFlashDetection()
        det.ModelTag = f"impactFlashDetection{band.name}16"
        for name in _DETECTOR_SETTINGS:
            setattr(det, name, getattr(ref, name))
        det.inputChannel = i
        det.inputScale = float(cam.bandGainElectronsPerDN[i]) / float(cam.electronsPerDN)
        det.imageInMsg.subscribeTo(cam.bandImageOutMsg)
        SimBase.AddModelToTask(task, det, priority)
        rec = det.opnavCirclesOutMsg.recorder()
        SimBase.AddModelToTask(task, rec, 1)
        out[band.name] = (det, rec)
    return out


def write_band_detector_csvs(band_detectors, folder="."):
    r"""Write one CSV per band detector, in the same format as the scenario's
    impact_flash_new.csv (time_s,valid,x,y,radius), so run_flash_cases.py
    scores them the same way. Returns the file names."""
    import os
    names = []
    for band, (_, rec) in band_detectors.items():
        times = np.asarray(rec.times()) / 1e9
        valid = np.asarray(rec.valid)
        centers = np.asarray(rec.circlesCenters)
        radii = np.asarray(rec.circlesRadii)
        name = BAND_DETECTOR_CSV.format(band=band)
        np.savetxt(os.path.join(folder, name),
                   np.column_stack((times, valid, centers[:, 0], centers[:, 1], radii[:, 0])),
                   delimiter=",", header="time_s,valid,x,y,radius", comments="")
        print(f"{name}: {len(valid)} frames, {np.count_nonzero(valid)} valid detections")
        names.append(name)
    return names
