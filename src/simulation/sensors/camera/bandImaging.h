/*
 ISC License

 Multi-band (VIS / NIR / J) image formation for the camera module's bandMode.
 Header-only and OpenCV-only, so it can be unit-tested without Basilisk
 (see _UnitTest/test_bandImaging.cpp).

 Per band b, per frame:
   1. background  e_b = gray * electronsPerGray * backgroundScale_b     [e-]
   2. flash       e_b += E_b * (pixel-integrated Gaussian PSF at (u, v))
   3. sensor      e_b += dark_b ;  e_b += sqrt(max(e_b,0) + read_b^2) * N(0,1)
   4. cosmic rays Poisson(rate_b) hits, each a few-pixel deposit, independent per band
   5. digitize    DN_b = round(clip(e_b, 0, fullWell_b) / gain_b)            [16-bit]
*/
#ifndef BAND_IMAGING_H
#define BAND_IMAGING_H

#include <cmath>
#include <vector>
#include "opencv2/core.hpp"
#include "opencv2/imgproc.hpp"

namespace bandimg {

/*! Sensor numbers for one band. */
struct BandSensor {
    double backgroundScale{1.0};   //!< [-] band brightness of the rendered Moon relative to the gray render
    double readNoiseElectrons{7.0};//!< [e- rms]
    double darkElectrons{0.0};     //!< [e-/pixel/frame] dark signal + stray light (mean)
    double fullWellElectrons{45000.0}; //!< [e-] saturation
    double gainElectronsPerDN{11.0};   //!< [e-/DN] output conversion gain (45 ke- / 4095 ~ 12-bit)
    double cosmicRaysPerFrame{0.0};    //!< [-] mean number of hits per frame (Poisson)
    double cosmicRayElectrons{3000.0}; //!< [e-] typical charge of one hit (spread over 1-2 pixels)
};

/*! Rendered 8-bit gray image -> float electrons for one band. */
inline cv::Mat grayToElectrons(const cv::Mat& gray8, double electronsPerGray, double scale)
{
    cv::Mat e;
    gray8.convertTo(e, CV_32F, electronsPerGray * scale);
    return e;
}

/*! Fraction of a 1-D Gaussian (mean mu, sigma s) that falls in [a, b]. */
inline double gaussFraction(double a, double b, double mu, double s)
{
    const double k = 1.0 / (std::sqrt(2.0) * s);
    return 0.5 * (std::erf((b - mu) * k) - std::erf((a - mu) * k));
}

/*! Adds a point source of totalElectrons at sub-pixel (u, v) (pixel centres at integers,
 *  u = column, v = row), spread by a Gaussian PSF of sigmaPx and integrated over each
 *  pixel, so the electrons that land in the image add up to totalElectrons (minus what
 *  falls off the edge). */
inline void addGaussianPsf(cv::Mat& e, double u, double v, double sigmaPx, double totalElectrons)
{
    if (totalElectrons <= 0.0 || !std::isfinite(u) || !std::isfinite(v)) { return; }
    const double s = std::max(sigmaPx, 0.05);
    const int r = std::max(1, (int)std::ceil(4.0 * s));
    const int cx = (int)std::lround(u), cy = (int)std::lround(v);
    for (int y = cy - r; y <= cy + r; ++y) {
        if (y < 0 || y >= e.rows) { continue; }
        const double fy = gaussFraction(y - 0.5, y + 0.5, v, s);
        float* row = e.ptr<float>(y);
        for (int x = cx - r; x <= cx + r; ++x) {
            if (x < 0 || x >= e.cols) { continue; }
            row[x] += (float)(totalElectrons * fy * gaussFraction(x - 0.5, x + 0.5, u, s));
        }
    }
}

/*! Shot + read noise and dark/stray signal, Gaussian approximation of Poisson
 *  (good above a few tens of electrons per pixel). */
inline void addSensorNoise(cv::Mat& e, const BandSensor& p, cv::RNG& rng)
{
    e += p.darkElectrons;
    cv::Mat var;
    cv::max(e, 0.0, var);
    var += p.readNoiseElectrons * p.readNoiseElectrons;
    cv::Mat sigma;
    cv::sqrt(var, sigma);
    cv::Mat z(e.size(), CV_32F);
    rng.fill(z, cv::RNG::NORMAL, cv::Scalar::all(0.0), cv::Scalar::all(1.0));
    e += z.mul(sigma);
}

/*! Poisson draw for a small mean (Knuth). */
inline int poisson(double lambda, cv::RNG& rng)
{
    if (lambda <= 0.0) { return 0; }
    const double L = std::exp(-lambda);
    int k = 0;
    double prob = 1.0;
    do { ++k; prob *= rng.uniform(0.0, 1.0); } while (prob > L && k < 10000);
    return k - 1;
}

/*! Cosmic-ray hits: each lands on a random pixel with 0.5-1.5 x cosmicRayElectrons;
 *  half of the hits share 30 % of their charge with one random neighbour. One call
 *  per band, so a hit shows in one band only, as on separate detectors. */
inline int addCosmicRays(cv::Mat& e, const BandSensor& p, cv::RNG& rng)
{
    const int n = poisson(p.cosmicRaysPerFrame, rng);
    for (int i = 0; i < n; ++i) {
        const int x = rng.uniform(0, e.cols), y = rng.uniform(0, e.rows);
        const double q = p.cosmicRayElectrons * rng.uniform(0.5, 1.5);
        if (rng.uniform(0.0, 1.0) < 0.5) {
            const int dx = rng.uniform(-1, 2), dy = rng.uniform(-1, 2);
            const int x2 = std::min(std::max(x + dx, 0), e.cols - 1);
            const int y2 = std::min(std::max(y + dy, 0), e.rows - 1);
            e.at<float>(y, x) += (float)(0.7 * q);
            e.at<float>(y2, x2) += (float)(0.3 * q);
        } else {
            e.at<float>(y, x) += (float)q;
        }
    }
    return n;
}

/*! Electrons -> 16-bit DN with full-well saturation. */
inline cv::Mat electronsToDN16(const cv::Mat& e, const BandSensor& p)
{
    cv::Mat c;
    cv::min(cv::max(e, 0.0), p.fullWellElectrons, c);
    cv::Mat dn;
    c.convertTo(dn, CV_16U, 1.0 / std::max(p.gainElectronsPerDN, 1e-9));   // rounds
    return dn;
}

/*! Electrons -> 8-bit gray, full well at 255 (for the legacy single-band output). */
inline cv::Mat electronsTo8bit(const cv::Mat& e, const BandSensor& p)
{
    cv::Mat out;
    e.convertTo(out, CV_8U, 255.0 / std::max(p.fullWellElectrons, 1.0));   // rounds, saturates
    return out;
}

}  // namespace bandimg

#endif
