// Standalone checks of bandImaging.h (OpenCV only, no Basilisk):
//   g++ -std=c++17 -O2 -I.. $(pkg-config --cflags opencv4) test_bandImaging.cpp
//       $(pkg-config --libs opencv4) -o test_bandImaging && ./test_bandImaging
// (one command; on a Mac with Homebrew OpenCV the pkg-config parts are the same).
#include <cstdio>
#include <cmath>
#include "bandImaging.h"

static int failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL: %s\n", msg); ++failures; } \
                              else { std::printf("ok:   %s\n", msg); } } while (0)

int main()
{
    using namespace bandimg;

    // 1. PSF: conserves electrons and its centroid sits at (u, v)
    {
        cv::Mat e = cv::Mat::zeros(64, 64, CV_32F);
        addGaussianPsf(e, 30.3, 20.7, 0.8, 10000.0);
        double total = cv::sum(e)[0];
        double sx = 0, sy = 0;
        for (int y = 0; y < e.rows; ++y)
            for (int x = 0; x < e.cols; ++x) { sx += x * e.at<float>(y, x); sy += y * e.at<float>(y, x); }
        CHECK(std::fabs(total - 10000.0) < 1.0, "PSF conserves electrons");
        CHECK(std::fabs(sx / total - 30.3) < 1e-3 && std::fabs(sy / total - 20.7) < 1e-3,
              "PSF centroid at (u, v) = (30.3, 20.7)");
        cv::Mat edge = cv::Mat::zeros(8, 8, CV_32F);
        addGaussianPsf(edge, -20.0, 3.0, 0.8, 1000.0);
        CHECK(cv::sum(edge)[0] == 0.0, "PSF far outside the image adds nothing");
    }

    // 2. Sensor noise: mean = signal + dark, variance = signal + dark + read^2
    {
        BandSensor p; p.readNoiseElectrons = 7.0; p.darkElectrons = 300.0;
        cv::Mat e(400, 400, CV_32F, cv::Scalar(1000.0f));
        cv::RNG rng(1);
        addSensorNoise(e, p, rng);
        cv::Scalar m, s; cv::meanStdDev(e, m, s);
        const double expSd = std::sqrt(1300.0 + 49.0);
        CHECK(std::fabs(m[0] - 1300.0) < 0.5, "noise mean = signal + dark");
        CHECK(std::fabs(s[0] / expSd - 1.0) < 0.01, "noise sd = sqrt(signal + dark + read^2)");
    }

    // 3. Independent generators per band give different noise
    {
        BandSensor p;
        cv::Mat a(50, 50, CV_32F, cv::Scalar(500.0f)), b = a.clone();
        cv::RNG r1(10), r2(11);
        addSensorNoise(a, p, r1); addSensorNoise(b, p, r2);
        CHECK(cv::norm(a, b) > 0.0, "different seeds -> different noise");
    }

    // 4. Cosmic rays: none at rate 0; Poisson mean at rate 5
    {
        BandSensor p; p.cosmicRaysPerFrame = 0.0;
        cv::Mat e = cv::Mat::zeros(32, 32, CV_32F);
        cv::RNG rng(3);
        CHECK(addCosmicRays(e, p, rng) == 0 && cv::sum(e)[0] == 0.0, "no hits at rate 0");
        p.cosmicRaysPerFrame = 5.0;
        long n = 0;
        for (int i = 0; i < 4000; ++i) { cv::Mat f = cv::Mat::zeros(32, 32, CV_32F); n += addCosmicRays(f, p, rng); }
        CHECK(std::fabs(n / 4000.0 - 5.0) < 0.15, "mean hits per frame = rate");
    }

    // 5. Digitizing: rounding, saturation, 16-bit
    {
        BandSensor p; p.fullWellElectrons = 45000.0; p.gainElectronsPerDN = 11.0;
        cv::Mat e = (cv::Mat_<float>(1, 4) << -50.f, 110.f, 116.f, 1e6f);
        cv::Mat dn = electronsToDN16(e, p);
        CHECK(dn.type() == CV_16U, "output is 16-bit");
        CHECK(dn.at<uint16_t>(0, 0) == 0 && dn.at<uint16_t>(0, 1) == 10 && dn.at<uint16_t>(0, 2) == 11
              && dn.at<uint16_t>(0, 3) == (uint16_t)std::lround(45000.0 / 11.0),
              "DN = round(clip(e, 0, full well) / gain)");
    }

    // 6. Legacy 8-bit output reproduces the render when scale = 1 and k = full well / 255
    {
        BandSensor p; p.fullWellElectrons = 45000.0;
        cv::Mat gray = (cv::Mat_<uchar>(1, 3) << 0, 23, 146);
        cv::Mat e = grayToElectrons(gray, 45000.0 / 255.0, 1.0);
        cv::Mat back = electronsTo8bit(e, p);
        CHECK(cv::norm(back, gray, cv::NORM_INF) == 0.0, "noise-free 8-bit output = input render");
    }

    std::printf(failures ? "\n%d FAILED\n" : "\nall passed\n", failures);
    return failures ? 1 : 0;
}
