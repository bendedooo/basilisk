// Checks for the inputChannel / inputScale options of impactFlashDetection.
//
// 1. Default settings (inputChannel = -1, inputScale = 1) give exactly the same
//    output as the module before the change, frame by frame, on 8-bit images
//    (needs a copy of the old module renamed OldDetection: old_ifd.h/.cpp).
// 2. A 16-bit single band, read with inputChannel and inputScale = 1/16, finds
//    the same flashes as the 8-bit gray path on the same scene (values x 16).
// 3. In a 3-band 16-bit image, a flash present only in band 2 (J) is found when
//    reading channel 2 and not when reading channel 0 (VIS).
// 4. A channel that is not in the image gives a warning and no detection.
//
// Build (from this folder), with the module source and Basilisk headers or stubs:
//   g++ -std=c++17 -O1 -I<stubs> -I<module dir> -I/usr/include/opencv4 \
//       test_impactFlashDetection16.cpp <module dir>/impactFlashDetection.cpp old_ifd.cpp \
//       -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -o t && ./t
#include "impactFlashDetection.h"
#include "old_ifd.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdio>
#include <cmath>
#include <vector>

static int failures = 0;
#define CHECK(cond, msg) do { if (cond) std::printf("PASS  %s\n", msg); \
    else { std::printf("FAIL  %s\n", msg); failures++; } } while (0)

static std::vector<unsigned char> buf;
static void feed(const cv::Mat& img, uint64_t t) {
    buf.clear();
    cv::imencode(".png", img, buf, {cv::IMWRITE_PNG_COMPRESSION, 0});
    CameraImageMsgPayload& in = StubStore<CameraImageMsgPayload>::in;
    in.valid = 1; in.timeTag = t; in.cameraID = 1;
    in.imagePointer = buf.data(); in.imageBufferLength = (int32_t)buf.size();
    in.imageType = img.channels();
}
static OpNavCirclesMsgPayload out() { return StubStore<OpNavCirclesMsgPayload>::last; }

template<class D> static void configure(D& d) {
    d.warmupFrames = 20; d.sigmaMin = 0.3; d.varianceWindow = 5; d.sigmaDilate = 1;
    d.limbMargin = 4; d.minimumArea = 2;
}

// Scene: a disc (Moon) of brightness ~40 gray levels with texture, noise sigma
// `noise` gray levels, and a Gaussian flash of `amp` gray levels at (px, py)
// in frames [f0, f0 + 2).
static cv::Mat sceneFloat(int f, double noise, double amp, int f0, cv::RNG& rng) {
    cv::Mat s(128, 128, CV_32F);
    for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) {
        double r = std::hypot(x - 64.0, y - 64.0);
        s.at<float>(y, x) = r < 50 ? 40.0f + 8.0f * std::sin(x * 0.3) * std::cos(y * 0.2) : 0.0f;
    }
    cv::Mat n(s.size(), CV_32F); rng.fill(n, cv::RNG::NORMAL, 0.0, noise);
    s += n;
    if (f >= f0 && f < f0 + 2) {
        double a = (f == f0) ? amp : 0.5 * amp;
        for (int y = 60; y < 70; y++) for (int x = 70; x < 80; x++)
            s.at<float>(y, x) += (float)(a * std::exp(-((x - 74.3) * (x - 74.3) + (y - 64.6) * (y - 64.6)) / (2 * 0.8 * 0.8)));
    }
    return s;
}

int main() {
    const int N = 40, F0 = 30;

    // ---- 1. default settings identical to the old module ----
    {
        ImpactFlashDetection nd; OldDetection od; configure(nd); configure(od);
        nd.Reset(0); od.Reset(0);
        cv::RNG rng(7);
        int same = 0, newHits = 0;
        for (int f = 0; f < N; f++) {
            cv::Mat s = sceneFloat(f, 1.0, 20.0, F0, rng), g8, bgr;
            s.convertTo(g8, CV_8U);
            cv::cvtColor(g8, bgr, cv::COLOR_GRAY2BGR);
            uint64_t t = (uint64_t)(f + 1) * 33333333ULL;
            feed(bgr, t); nd.UpdateState(t); OpNavCirclesMsgPayload a = out();
            feed(bgr, t); od.UpdateState(t); OpNavCirclesMsgPayload b = out();
            bool eq = a.valid == b.valid && a.circlesCenters[0] == b.circlesCenters[0]
                      && a.circlesCenters[1] == b.circlesCenters[1] && a.circlesRadii[0] == b.circlesRadii[0];
            same += eq; newHits += a.valid;
        }
        std::printf("      default: %d/%d frames identical, %d detections\n", same, N, newHits);
        CHECK(same == N, "default settings: output identical to the old module on every frame");
        CHECK(newHits >= 1, "default settings: the 8-bit flash is detected");
    }

    // ---- 2. 16-bit band with inputScale finds the same flash as 8-bit gray ----
    {
        ImpactFlashDetection d8, d16; configure(d8); configure(d16);
        d16.inputChannel = 0; d16.inputScale = 1.0 / 16.0;
        d8.Reset(0); d16.Reset(0);
        cv::RNG rng(11);
        std::vector<int> hit8, hit16; double dx = 0, dy = 0;
        for (int f = 0; f < N; f++) {
            cv::Mat s = sceneFloat(f, 1.0, 20.0, F0, rng), g8, bgr, g16;
            s.convertTo(g8, CV_8U);
            cv::cvtColor(g8, bgr, cv::COLOR_GRAY2BGR);
            g8.convertTo(g16, CV_16U, 16.0);           // same values, 16x finer units
            uint64_t t = (uint64_t)(f + 1) * 33333333ULL;
            feed(bgr, t); d8.UpdateState(t); OpNavCirclesMsgPayload a = out();
            feed(g16, t); d16.UpdateState(t); OpNavCirclesMsgPayload b = out();
            if (a.valid) hit8.push_back(f);
            if (b.valid) hit16.push_back(f);
            if (a.valid && b.valid) { dx = a.circlesCenters[0] - b.circlesCenters[0]; dy = a.circlesCenters[1] - b.circlesCenters[1]; }
        }
        CHECK(!hit16.empty() && hit8 == hit16, "16-bit band (inputScale 1/16): same detection frames as 8-bit gray");
        CHECK(std::fabs(dx) < 1e-6 && std::fabs(dy) < 1e-6, "16-bit band: same flash centroid as 8-bit gray");
    }

    // ---- 3. 3-band 16-bit: flash only in J, found in channel 2 only ----
    {
        ImpactFlashDetection dV, dJ; configure(dV); configure(dJ);
        dV.inputChannel = 0; dJ.inputChannel = 2;
        dV.inputScale = dJ.inputScale = 11.0 / 176.0;  // camera bandMode: 11 e-/DN vs 176 e-/gray level
        dV.Reset(0); dJ.Reset(0);
        cv::RNG rngV(3), rngN(4), rngJ(5);
        int hitV = 0, hitJ = 0; double jx = 0, jy = 0;
        for (int f = 0; f < N; f++) {
            // in 8-bit gray-level units: noise 0.4, flash 6 gray levels in J only
            cv::Mat v = sceneFloat(f, 0.4, 0.0, F0, rngV), n = sceneFloat(f, 0.4, 0.0, F0, rngN),
                    j = sceneFloat(f, 0.4, 6.0, F0, rngJ);
            std::vector<cv::Mat> ch(3); cv::Mat img;
            v.convertTo(ch[0], CV_16U, 176.0 / 11.0); n.convertTo(ch[1], CV_16U, 176.0 / 11.0);
            j.convertTo(ch[2], CV_16U, 176.0 / 11.0);
            cv::merge(ch, img);
            uint64_t t = (uint64_t)(f + 1) * 33333333ULL;
            feed(img, t); dV.UpdateState(t); hitV += out().valid;
            feed(img, t); dJ.UpdateState(t); OpNavCirclesMsgPayload b = out();
            if (b.valid && !hitJ) { jx = b.circlesCenters[0]; jy = b.circlesCenters[1]; }
            hitJ += b.valid;
        }
        std::printf("      J detections %d at (%.2f, %.2f), VIS detections %d\n", hitJ, jx, jy, hitV);
        CHECK(hitJ >= 1 && std::hypot(jx - 74.3, jy - 64.6) < 1.0, "3-band image: J-only flash found in channel 2 at the right place");
        CHECK(hitV == 0, "3-band image: no detection in channel 0 (no flash, no false alarm)");
    }

    // ---- 4. channel not in the image ----
    {
        ImpactFlashDetection d; configure(d); d.inputChannel = 2; d.Reset(0);
        cv::Mat g16(64, 64, CV_16U, cv::Scalar(1000));
        int hits = 0;
        for (int f = 0; f < 25; f++) { uint64_t t = (uint64_t)(f + 1) * 33333333ULL; feed(g16, t); d.UpdateState(t); hits += out().valid; }
        CHECK(hits == 0, "inputChannel beyond the image's channels: no detection, no crash");
    }

    std::printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
    return failures ? 1 : 0;
}
