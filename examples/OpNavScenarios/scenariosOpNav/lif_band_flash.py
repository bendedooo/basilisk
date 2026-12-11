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

    A(t) Phi_b is what the flash emits in the band, and A_ap / (f pi d^2) the share of
    it that the camera's aperture collects at distance d. f is the anisotropy factor
    of the lunar impact flash literature, which relates emitted power P to observed
    flux F by P = F f pi d^2: f = 2 for light emitted isotropically from the surface
    into the 2 pi sr hemisphere, f = 4 for light emitted high above the surface
    (Madiedo, Ortiz & Morales 2018, MNRAS 480, 5010, Eq. 2; Madiedo et al. 2014,
    arXiv:1402.5490, Eq. 1). f = 2 is the usual choice and the default here.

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
