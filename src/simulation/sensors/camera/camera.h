/*
 ISC License

 Copyright (c) 2016, Autonomous Vehicle Systems Lab, University of Colorado at Boulder

 Permission to use, copy, modify, and/or distribute this software for any
 purpose with or without fee is hereby granted, provided that the above
 copyright notice and this permission notice appear in all copies.

 THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
 WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
 MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
 ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
 WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
 ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
 OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

 */

#ifndef _CAMERA_H_
#define _CAMERA_H_

#include <stdint.h>
#include <math.h>
#include <Eigen/Dense>
#include "opencv2/opencv.hpp"
#include "opencv2/highgui.hpp"
#include "opencv2/core/mat.hpp"
#include "opencv2/imgcodecs.hpp"
#include "bandImaging.h"

#include "architecture/msgPayloadDefC/CameraImageMsgPayload.h"
#include "architecture/msgPayloadDefC/CameraConfigMsgPayload.h"
#include "architecture/messaging/messaging.h"

#include "architecture/_GeneralModuleFiles/sys_model.h"
#include "architecture/utilities/avsEigenMRP.h"
#include "architecture/utilities/bskLogging.h"

/*! @brief visual camera class */
class Camera: public SysModel {
public:
    Camera();
    ~Camera();
    
    void UpdateState(uint64_t currentSimNanos) override;
    void Reset(uint64_t currentSimNanos) override;
    void hsvAdjust(const cv::Mat&, cv::Mat &mDst);
    void bgrAdjustPercent(const cv::Mat&, cv::Mat &mDst);
    void addGaussianNoise(const cv::Mat&, cv::Mat &mDst, double, double);
    void addSaltPepper(const cv::Mat&, cv::Mat &mDst, float, float);
    void addCosmicRay(const cv::Mat&, cv::Mat &mDst, float, double, int);
    void addCosmicRayBurst(const cv::Mat&, cv::Mat &mDst, double);
    void addEmccdNoise(const cv::Mat&, cv::Mat &mDst);
    void makeBandImages(const cv::Mat& mSrc, cv::Mat &mVis8, cv::Mat &mBands16);
    void applyFilters(cv::Mat &mSource, cv::Mat &mDst);

public:
    std::string filename{};                //!< Filename for module to read an image directly
    ReadFunctor<CameraImageMsgPayload> imageInMsg;      //!< camera image input message
    Message<CameraImageMsgPayload> imageOutMsg;         //!< camera image output message
    Message<CameraConfigMsgPayload> cameraConfigOutMsg; //!< The name of the CameraConfigMsg output message
    std::string saveDir{};                 //!< The name of the directory to save images
    uint64_t sensorTimeTag{};              //!< [ns] Current time tag for sensor out
    int32_t saveImages{};                  //!< [-] 1 to save images to file for debugging
    
    /*! Camera parameters */
    char parentName[MAX_STRING_LENGTH]{};  //!< [-] Name of the parent body to which the camera should be attached
    int cameraIsOn{}; //!< [-] Is the camera currently taking images
    int cameraID{1}; //!< [-] Is the camera currently taking images
    int resolution[2]{512, 512};         //!< [-] Camera resolution, width/height in pixels (pixelWidth/pixelHeight in Unity) in pixels
    uint64_t renderRate{};       //!< [ns] Frame time interval at which to capture images in units of nanosecond
    double fieldOfView{0.7};       //!< [r] camera y-axis field of view edge-to-edge
    double cameraPos_B[3]{};     //!< [m] Camera position in body frame
    double sigma_CB[3]{};        //!< [-] MRP defining the orientation of the camera frame relative to the body frame
    char skyBox[MAX_STRING_LENGTH]{"black"}; //!< [-] name of skyboz in use
    int postProcessingOn{};       //!< Enable post-processing of camera image. Value of 0 (protobuffer default) to use viz default which is off, -1 for false, 1 for true
    double ppFocusDistance{};     //!< Distance to the point of focus, minimum value of 0.1, Value of 0 to turn off this parameter entirely.
    double ppAperture{};          //!<  Ratio of the aperture (known as f-stop or f-number). The smaller the value is, the shallower the depth of field is. Valid Setting Range: 0.05 to 32. Value of 0 to turn off this parameter entirely.
    double ppFocalLength{};       //!< [m] Valid setting range: 0.001m to 0.3m. Value of 0 to turn off this parameter entirely.
    int ppMaxBlurSize{};          //!< Convolution kernel size of the bokeh filter, which determines the maximum radius of bokeh. It also affects the performance (the larger the kernel is, the longer the GPU time is required). Depth textures Value of 1 for Small, 2 for Medium, 3 for Large, 4 for Extra Large. Value of 0 to turn off this parameter entirely.

    /*! Noise paramters */
    double gaussian{};        //!< Gaussian noise level
    double darkCurrent{};    //!< Dark current intensity
    double saltPepper{};    //!< Stuck and Dark pixels probability
    double cosmicRays{};        //!< Random cosmic rays (number)
    int noiseSeed{-1};          //!< Seed for the gaussian noise and cosmic rays. -1 (default) keeps the
                                //!< original behaviour: gaussian noise from OpenCV's global generator
                                //!< (same sequence every run) and cosmic rays seeded from the wall clock.
                                //!< >= 0: both are drawn from this seed, so runs with different seeds get
                                //!< independent noise and a run with the same seed repeats it exactly.
    double blurParam{};        //!< Blur over image in pixels

    /*! Signal-dependent (EMCCD-like) noise, used when noiseModel = 1 */
    int noiseModel{0};                  //!< 0 (default): original filters (gaussian added before blur, then
                                        //!< pixels below 6*gaussian set to 0). 1: blur first (optics), then
                                        //!< shot noise that grows with brightness, no black cutoff; the
                                        //!< gaussian setting is ignored. Seeded by noiseSeed like the others.
    double electronsPerDN{9.5};         //!< [e-/DN] photo-electrons per gray level, before EM gain. Sets how
                                        //!< bright the scene is in electrons; a smaller value means more noise.
    double excessNoiseFactor{1.41421356}; //!< EM-gain excess noise factor F (sqrt(2) for a high-gain EMCCD)
    double readNoiseElectrons{0.2};     //!< [e- rms] read noise referred to the input (read noise / EM gain)
    double darkElectrons{0.0};          //!< [e-/pixel/frame] dark signal plus clock-induced charge (mean)

    /*! Multi-band mode (VIS / NIR / J), used when bandMode = 1 (see bandImaging.h).
     *  The rendered image becomes the background of three bands (electrons = gray *
     *  electronsPerDN * bandBackgroundScale[b]); the flash is injected in electrons
     *  per band at (flashU, flashV); each band gets its own shot/read noise and cosmic
     *  rays. bandImageOutMsg: 3-channel 16-bit PNG, channel 0 (B) = VIS, 1 (G) = NIR,
     *  2 (R) = J. imageOutMsg: the VIS band as an 8-bit image (full well = 255), so the
     *  existing detector and Hough circles keep working. Index 0/1/2 = VIS/NIR/J. */
    int bandMode{0};                    //!< 0 (default): off, module behaves as before. 1: multi-band
    Message<CameraImageMsgPayload> bandImageOutMsg;   //!< 3-band 16-bit image (bandMode = 1 only)
    double bandBackgroundScale[3]{1.0, 1.0, 1.0};     //!< [-] Moon brightness per band relative to the render
    double bandReadNoiseElectrons[3]{7.0, 7.0, 50.0}; //!< [e- rms] (J: InGaAs placeholder)
    double bandDarkElectrons[3]{300.0, 300.0, 300.0}; //!< [e-/pixel/frame] dark + stray light (mean)
    double bandFullWellElectrons[3]{45000.0, 45000.0, 45000.0}; //!< [e-] saturation
    double bandGainElectronsPerDN[3]{11.0, 11.0, 11.0};         //!< [e-/DN] 16-bit output gain (~12-bit range)
    double bandCosmicRaysPerFrame[3]{0.0, 0.0, 0.0};  //!< [-] mean cosmic-ray hits per frame, per band
    double cosmicRayElectrons{3000.0};  //!< [e-] typical charge of one hit
    /*! Flash to inject this frame; a flash injector module sets these before the camera runs */
    int flashActive{0};                 //!< 1: add the flash this frame
    double flashU{0.0};                 //!< [px] column of the flash centre (pixel centres at integers)
    double flashV{0.0};                 //!< [px] row of the flash centre
    double flashPsfSigmaPx{0.7};        //!< [px] Gaussian PSF width of the optics
    double flashElectrons[3]{0.0, 0.0, 0.0}; //!< [e-] flash electrons collected this exposure, per band
    Eigen::Vector3d hsv{Eigen::Vector3d::Zero()};    //!< (double) HSV color correction, H (-pi/pi) hue shift, S and V are percent multipliers
    Eigen::Vector3d bgrPercent{Eigen::Vector3d::Zero()}; //!< (int) BGR color correction values as percent

    BSKLogger bskLogger;                      //!< -- BSK Logging

private:
    uint64_t localCurrentSimNanos{};
    cv::RNG noiseRng;           //!< gaussian-noise generator, re-seeded from noiseSeed in Reset()
    void* pointImageOut{nullptr};      //!< void pointer for image memory passing
    cv::RNG bandRng[3];                //!< per-band noise generators (bandMode = 1), seeded in Reset()
    void* pointBandImageOut{nullptr};  //!< memory of the 3-band image passed in bandImageOutMsg
    bandimg::BandSensor bandSensor(int b) const;
};

/* @} */
#endif
