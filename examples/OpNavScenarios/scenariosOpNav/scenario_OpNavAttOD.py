#
#  Permission to use, copy, modify, and/or distribute this software for any
#  purpose with or without fee is hereby granted, provided that the above
#  copyright notice and this permission notice appear in all copies.
#
#  THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
#  WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
#  MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
#  ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
#  WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
#  ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
#  OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
#
r"""
Overview
--------

This scenario uses the OpNav FSW stack to perform both pointing towards the target planet, and Orbit Determination.
As the primary scenario for OpNav, it will be detailed more carefully.

The orbit is a 18,000km orbit around Mars, with eccentricity of 0.6, and is pictured alongside the measurements:

.. image:: /_images/static/Orbit_OpNav.svg
   :width: 500px
   :align: center

Hough Circles is the image processing method used. After processing measurements through a Orbit Determination Filter,
spacecraft position and velocity estimates are pictured in the Mars-frame:

    .. image:: /_images/static/Filterpos1_1.svg
       :width: 300
    .. image:: /_images/static/Filtervel1_1.svg
       :width: 300
    .. image:: /_images/static/Filterpos2_1.svg
       :width: 300
    .. image:: /_images/static/Filtervel2_1.svg
       :width: 300
    .. image:: /_images/static/Filterpos3_1.svg
       :width: 300
    .. image:: /_images/static/Filtervel3_1.svg
       :width: 300



More details can be found in Chapter 2 of `Thibaud Teil's PhD thesis <http://hanspeterschaub.info/Papers/grads/ThibaudTeil.pdf>`_.

The script can be run at full length by calling::

    python3 scenario_OpNavAttOD.py

"""


# Get current file path
import inspect
import os
import sys
import time

from Basilisk.utilities import simHelpers
from Basilisk.utilities import RigidBodyKinematics as rbk
# Import utilities
from Basilisk.utilities import orbitalMotion, macros

filename = inspect.getframeinfo(inspect.currentframe()).filename
path = os.path.dirname(os.path.abspath(filename))

# Import master classes: simulation base class and scenario base class
sys.path.append(path + '/..')
from BSK_OpNav import BSKSim, BSKScenario
import BSK_OpNavDynamics, BSK_OpNavFsw
import numpy as np
import spiceypy as spice
from Basilisk.utilities.supportDataTools.dataFetcher import get_path, DataFile

# Import plotting file for your scenario
sys.path.append(path + '/../plottingOpNav')
import OpNav_Plotting as BSK_plt

# Live lunar impact flash geolocation (method B running, method A on truth as cross-check)
sys.path.append(path)
from lif_geolocator import LifGeolocator

# Create your own scenario child class
class scenario_OpNav(BSKScenario):
    """Main Simulation Class"""
    def __init__(self, masterSim, showPlots=False):
        super(scenario_OpNav, self).__init__(masterSim, showPlots)
        self.name = 'scenario_opnav'
        self.masterSim = masterSim
        self.filterUse = "relOD"

        # declare additional class variables
        self.opNavRec = None
        #test
        self.pixelLineRec = None
        self.horizonNavRec = None
        #test
        self.circlesRec = None
        self.scRec = None
        self.filtRec = None
        self.flashCirclesRec = None
        self.impactFlashCirclesRec = None
        self.lifGeo = None


    def configure_initial_conditions(self):
        # Configure Dynamics initial conditions
        #oe = orbitalMotion.ClassicElements()
        #oe.a = 18000 * 1E3  # meters
        #oe.e = 0.6
        #oe.i = 10 * macros.D2R
        #oe.Omega = 25. * macros.D2R
        #oe.omega = 190. * macros.D2R
        #oe.f = 80. * macros.D2R  # 90 good
        #mu = self.masterSim.get_DynModel().gravFactory.gravBodies['moon'].mu

        #rN, vN = orbitalMotion.elem2rv(mu, oe)
        #orbitalMotion.rv2elem(mu, rN, vN)
        # Get spacecraft state from the local SPK trajectory
        orbit_spk_path = os.path.expanduser("~/Downloads/orbit.bsp")

        spice.furnsh(str(get_path(DataFile.EphemerisData.naif0012)))
        spice.furnsh(str(get_path(DataFile.EphemerisData.de430)))
        spice.furnsh(orbit_spk_path)

        spk_ids = sorted(spice.spkobj(orbit_spk_path))
        if len(spk_ids) != 1:
            raise RuntimeError(
                f"Expected one object in {orbit_spk_path}, "
                f"found {len(spk_ids)}."
            )

        et = spice.str2et("2030 JUN 23 06:02:00 TDB")
        state_km, _ = spice.spkezr(
            str(spk_ids[0]), et, "J2000", "NONE", "MOON"
        )

        rN = np.asarray(state_km[:3]) * 1000.0
        vN = np.asarray(state_km[3:]) * 1000.0





        bias = [0, 0, -2]
        rError= np.array([10000.,10000., -10000])
        vError= np.array([100, -10, 10])
        #MRP= [0,0,0]
        # Point the camera's +Z axis toward the Moon at the initial epoch
        z_B_N = -rN / np.linalg.norm(rN)

        ref_N = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(ref_N, z_B_N)) > 0.95:
            ref_N = np.array([0.0, 1.0, 0.0])

        x_B_N = np.cross(ref_N, z_B_N)
        x_B_N /= np.linalg.norm(x_B_N)
        y_B_N = np.cross(z_B_N, x_B_N)

        C_BN = np.vstack((x_B_N, y_B_N, z_B_N))
        # Rotate the camera 180 degrees about its viewing axis
        C_flip = np.diag([-1.0, -1.0, 1.0])
        C_BN = C_flip @ C_BN
        MRP = rbk.C2MRP(C_BN).tolist()
        if self.filterUse =="relOD":
            self.masterSim.get_FswModel().relativeOD.stateInit = (rN + rError).tolist() + (vN + vError).tolist()
        if self.filterUse == "bias":
            self.masterSim.get_FswModel().relativeOD.stateInit = (rN + rError).tolist() + (vN + vError).tolist() + bias
        self.masterSim.get_DynModel().scObject.hub.r_CN_NInit = rN
        self.masterSim.get_DynModel().scObject.hub.v_CN_NInit = vN
        self.masterSim.get_DynModel().scObject.hub.sigma_BNInit = [[MRP[0]], [MRP[1]], [MRP[2]]]  # sigma_BN_B
        self.masterSim.get_DynModel().scObject.hub.omega_BN_BInit = [[0.0], [0.0], [0.0]]  # rad/s - omega_BN_B

        qNoiseIn = np.identity(6)
        qNoiseIn[0:3, 0:3] = qNoiseIn[0:3, 0:3] * 1E-3 * 1E-3
        qNoiseIn[3:6, 3:6] = qNoiseIn[3:6, 3:6] * 1E-4 * 1E-4
        self.masterSim.get_FswModel().relativeOD.qNoise = qNoiseIn.reshape(36).tolist()
        self.masterSim.get_FswModel().imageProcessing.noiseSF = 1
        self.masterSim.get_FswModel().relativeOD.noiseSF = 5

        self.masterSim.get_DynModel().cameraMod.cameraIsOn = 1
        # Camera noise params
        # self.masterSim.get_DynModel().cameraMod.gaussian = 5
        # self.masterSim.get_DynModel().cameraMod.darkCurrent = 0.5
        # self.masterSim.get_DynModel().cameraMod.saltPepper = 1
        self.masterSim.get_DynModel().cameraMod.cosmicRays = 1
        # self.masterSim.get_DynModel().cameraMod.blurParam = 5

    def log_outputs(self):
        # Dynamics process outputs: log messages below if desired.
        FswModel = self.masterSim.get_FswModel()
        DynModel = self.masterSim.get_DynModel()

        # FSW process outputs
        samplingTime = self.masterSim.get_FswModel().processTasksTimeStep

        if self.filterUse == "relOD":
            self.filtRec = FswModel.relativeOD.filtDataOutMsg.recorder(samplingTime)
            self.masterSim.AddModelToTask(DynModel.taskName, self.filtRec)
            self.opNavRec = FswModel.opnavMsg.recorder(samplingTime)
            self.masterSim.AddModelToTask(DynModel.taskName, self.opNavRec)
            #test
            self.pixelLineRec = FswModel.pixelLine.opNavOutMsg.recorder(samplingTime)
            self.masterSim.AddModelToTask(DynModel.taskName, self.pixelLineRec)
            self.horizonNavRec = FswModel.horizonNav.opNavOutMsg.recorder(samplingTime)
            self.masterSim.AddModelToTask(DynModel.taskName, self.horizonNavRec)
            #test
        if self.filterUse == "bias":
            self.filtRec = FswModel.pixelLineFilter.filtDataOutMsg.recorder(samplingTime)
            self.masterSim.AddModelToTask(DynModel.taskName, self.filtRec)

        self.scRec = DynModel.scObject.scStateOutMsg.recorder(samplingTime)
        self.circlesRec = FswModel.opnavCirclesMsg.recorder(samplingTime)
        self.masterSim.AddModelToTask(DynModel.taskName, self.scRec)
        self.masterSim.AddModelToTask(DynModel.taskName, self.circlesRec)
        
        # Record baseline flash detector
        self.flashCirclesRec = None
        if USE_BASELINE_DETECTOR:
            self.flashCirclesRec = (
                FswModel.flashDetectionAvg.opnavCirclesOutMsg.recorder()
            )

        # Record new impact flash detector
        self.impactFlashCirclesRec = (
            FswModel.impactFlashDetection.opnavCirclesOutMsg.recorder()
        )

        # Add both recorders to the FSW detection task
        if USE_BASELINE_DETECTOR:
            self.masterSim.AddModelToTask(
                "flashDetectionTask", self.flashCirclesRec, 1
            )

        self.masterSim.AddModelToTask(
            "flashDetectionTask", self.impactFlashCirclesRec, 1
        )

        # Live LIF geolocation: runs in the flash task right after impactFlashDetection
        # (priority 13), so priority 12. Prints lat/lon/h of every detected flash.
        spice = DynModel.gravFactory.spiceObject
        self.lifGeo = LifGeolocator()
        self.lifGeo.flashInMsg.subscribeTo(FswModel.impactFlashDetection.opnavCirclesOutMsg)
        self.lifGeo.moonCircleInMsg.subscribeTo(FswModel.opnavCirclesMsg)      # Hough circle of the Moon
        self.lifGeo.cameraConfigInMsg.subscribeTo(DynModel.cameraMod.cameraConfigOutMsg)
        self.lifGeo.attNavInMsg.subscribeTo(DynModel.SimpleNavObject.attOutMsg)     # method B attitude
        self.lifGeo.scTruthInMsg.subscribeTo(DynModel.scObject.scStateOutMsg)       # method A truth
        self.lifGeo.moonStateInMsg.subscribeTo(spice.planetStateOutMsgs[DynModel.moon])
        self.masterSim.AddModelToTask("flashDetectionTask", self.lifGeo, 12)

        # Multi-band camera (VIS / NIR / J), only when BAND_MODE=1: the flash is injected
        # in each band by lif_band_flash.FlashInjector, which runs just before the camera.
        # Brightness: peakMagI in the flash config, else BAND_PEAK_MAG_I (default 9).
        self.flashInj = None
        self.bandDets = {}
        if os.environ.get("BAND_MODE") == "1":
            import json
            from lif_band_flash import setup_band_camera
            with open(os.environ["VIZ_FLASH_CONFIG"]) as fh:
                flash_cfg = json.load(fh)
            flash_cfg.setdefault("peakMagI", float(os.environ.get("BAND_PEAK_MAG_I", 9.0)))
            flash_cfg.setdefault("T0", 3000.0)
            self.flashInj = setup_band_camera(self.masterSim, DynModel, flash_cfg, verbose=True)
            # one impactFlashDetection per band on the 16-bit band image (same settings as the 8-bit one)
            from lif_band_flash import add_band_detectors
            self.bandDets = add_band_detectors(self.masterSim, FswModel, DynModel)
            print(f"BAND_MODE: flash injected in VIS/NIR/J, peak m_I = {flash_cfg['peakMagI']}, "
                  f"T0 = {flash_cfg['T0']} K")

        return

    def pull_outputs(self, showPlots):
        ## Spacecraft true states
        position_N = simHelpers.addTimeColumn(self.scRec.times(), self.scRec.r_BN_N)
        velocity_N = simHelpers.addTimeColumn(self.scRec.times(), self.scRec.v_BN_N)
        distances_km = np.linalg.norm(position_N[:, 1:4], axis=1) / 1e3

        print(f"\nInitial Moon distance: {distances_km[0]:,.3f} km")
        print(f"Final Moon distance:   {distances_km[-1]:,.3f} km")
        print(f"Minimum Moon distance: {distances_km.min():,.3f} km")
        print(f"Maximum Moon distance: {distances_km.max():,.3f} km")

        # ---- Live LIF geolocation results ----
        self.lifGeo.write_csv("impact_flash_locations.csv")
        print(f"\nLIF geolocation: {len(self.lifGeo.rows)} flash candidates located, "
              f"saved to impact_flash_locations.csv")
        if self.flashInj is not None:
            import csv
            rows = self.flashInj.rows
            with open("impact_flash_injected.csv", "w", newline="") as fh:
                if rows:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
            print(f"BAND_MODE: flash injected in {len(rows)} frames, saved to impact_flash_injected.csv")
        if getattr(self, 'bandDets', None):
            from lif_band_flash import write_band_detector_csvs
            write_band_detector_csvs(self.bandDets)

        ## Attitude
        sigma_BN = simHelpers.addTimeColumn(self.scRec.times(), self.scRec.sigma_BN)

        ## Image processing
        circleCenters = simHelpers.addTimeColumn(self.circlesRec.times(), self.circlesRec.circlesCenters)
        circleRadii = simHelpers.addTimeColumn(self.circlesRec.times(), self.circlesRec.circlesRadii)
        validCircle = simHelpers.addTimeColumn(self.circlesRec.times(), self.circlesRec.valid)
        
        flash_valid = np.asarray(self.impactFlashCirclesRec.valid).astype(bool)
        flash_centers = np.asarray(self.impactFlashCirclesRec.circlesCenters)
        
        flash_time_ns = np.asarray(self.impactFlashCirclesRec.timeTag)

        if np.any(flash_valid):
            detected_indices = np.flatnonzero(flash_valid)
            first_idx = detected_indices[0]

            first_time_ns = flash_time_ns[first_idx]
            first_time_s = first_time_ns / 1e9

        #     print("\n--- FIRST FLASH CANDIDATE ---")
        #     print(f"Recorder index: {first_idx}")
        #     print(f"Frame timestamp: {first_time_ns} ns")
        #     print(f"Simulation time: {first_time_s:.6f} s")
        #     print(f"Detected center (pixels): {flash_centers[first_idx]}")
        #     print(f"Total valid detections: {len(detected_indices)}")
        # else:
        #     print("\nNo valid flash candidates detected.")

        # print("Average-frame detector valid outputs:", int(flash_valid.sum()))

        # if flash_valid.any():
        #     print("Detected flash centers [pixels]:")
        #     print(flash_centers[flash_valid, :2])
        # else:
        #     print("No flash candidates reported during this run.")
        
        flash_valid = np.asarray(self.impactFlashCirclesRec.valid).astype(bool)
        flash_times_s = np.asarray(self.impactFlashCirclesRec.timeTag) / 1e9
        recorder_times_s = np.asarray(self.impactFlashCirclesRec.times()) / 1e9
        flash_centers = np.asarray(self.impactFlashCirclesRec.circlesCenters)

                # ============================================================
        # Export baseline and new detector results
        # ============================================================

        def export_detector_results(recorder, filename):

            times = np.asarray(recorder.times()) / 1e9
            valid = np.asarray(recorder.valid)

            centers = np.asarray(recorder.circlesCenters)
            radii = np.asarray(recorder.circlesRadii)

            data = np.column_stack((
                times,
                valid,
                centers[:, 0],
                centers[:, 1],
                radii[:, 0]
            ))

            np.savetxt(
                filename,
                data,
                delimiter=",",
                header="time_s,valid,x,y,radius",
                comments=""
            )

            print("\nFile:", filename)
            print("Total frames:", len(valid))
            print("Valid detections:", np.count_nonzero(valid))


        print("\n========== FLASH DETECTION COMPARISON ==========")

        if USE_BASELINE_DETECTOR:
            export_detector_results(
                self.flashCirclesRec,
                "impact_flash_baseline.csv"
            )

        export_detector_results(
            self.impactFlashCirclesRec,
            "impact_flash_new.csv"
        )

        print("================================================")

        detected_indices = np.flatnonzero(flash_valid)

        print("\n--- ALL FLASH CANDIDATES: TIME AND CENTER ---")
        print(f"Total valid detections: {len(detected_indices)}")

        for idx in detected_indices:
            center = flash_centers[idx]
            print(
                f"recorder time = {recorder_times_s[idx]:.3f} s, "
                f"frame timeTag = {flash_times_s[idx]:.3f} s, "
                f"center = ({center[0]:.2f}, {center[1]:.2f}) pixels"
            )
        
        if self.filterUse == "bias":
            NUM_STATES = 9
            ## Navigation results
            navState = simHelpers.addTimeColumn(self.filtRec.times(), self.filtRec.state)
            navCovar = simHelpers.addTimeColumn(self.filtRec.times(), self.filtRec.covar)
            navPostFits = simHelpers.addTimeColumn(self.filtRec.times(), self.filtRec.postFitRes)
        if self.filterUse == "relOD":
            NUM_STATES = 6
            ## Navigation results
            navState = simHelpers.addTimeColumn(self.filtRec.times(), self.filtRec.state)
            navCovar = simHelpers.addTimeColumn(self.filtRec.times(), self.filtRec.covar)
            navPostFits = simHelpers.addTimeColumn(self.filtRec.times(), self.filtRec.postFitRes)
            measPos = simHelpers.addTimeColumn(self.opNavRec.times(), self.opNavRec.r_BN_N)
            r_C = simHelpers.addTimeColumn(self.opNavRec.times(), self.opNavRec.r_BN_C)
            measCovar = simHelpers.addTimeColumn(self.opNavRec.times(), self.opNavRec.covar_N)
            covar_C = simHelpers.addTimeColumn(self.opNavRec.times(), self.opNavRec.covar_C)
            # test
            print("Unique OpNav planet IDs:", np.unique(self.opNavRec.planetID))
            print("Combined opnavMsg planet IDs:", np.unique(self.opNavRec.planetID))
            print("pixelLine planet IDs:", np.unique(self.pixelLineRec.planetID))
            print(np.unique(self.pixelLineRec.planetID, return_counts=True))
            print("horizonNav planet IDs:", np.unique(self.horizonNavRec.planetID))
            #test

        sigma_CB = self.masterSim.get_DynModel().cameraMRP_CB
        sizeMM = self.masterSim.get_DynModel().cameraSize
        sizeOfCam = self.masterSim.get_DynModel().cameraRez
        focal = self.masterSim.get_DynModel().cameraFocal #in m

        pixelSize = []
        pixelSize.append(sizeMM[0] / sizeOfCam[0])
        pixelSize.append(sizeMM[1] / sizeOfCam[1])

        dcm_CB = rbk.MRP2C(sigma_CB)
        # Plot results
        BSK_plt.clear_all_plots()
        stateError = np.zeros([len(position_N[:,0]), NUM_STATES+1])
        navCovarLong = np.full([len(position_N[:,0]), 1+NUM_STATES*NUM_STATES], np.nan)
        navCovarLong[:,0] = np.copy(position_N[:,0])
        stateError[:, 0:4] = np.copy(position_N)
        stateError[:,4:7] = np.copy(velocity_N[:,1:])
        pixCovar = np.ones([len(circleCenters[:,0]), 3*3+1])
        pixCovar[:,0] = circleCenters[:,0]
        pixCovar[:,1:]*=np.array([1,0,0,0,1,0,0,0,2])
        if self.filterUse == "relOD":
            measError = np.full([len(measPos[:,0]), 4], np.nan)
            measError[:,0] = measPos[:,0]
            measError_C = np.full([len(measPos[:,0]), 5], np.nan)
            measError_C[:,0] = measPos[:,0]
        trueRhat_C = np.full([len(circleCenters[:,0]), 4], np.nan)
        trueR_C = np.full([len(circleCenters[:,0]), 4], np.nan)
        trueCircles = np.full([len(circleCenters[:,0]), 4], np.nan)
        trueCircles[:,0] = circleCenters[:,0]
        trueRhat_C[:,0] = circleCenters[:,0]
        trueR_C[:,0] = circleCenters[:,0]
        truth = np.zeros([len(position_N[:,0]), 7])
        truth[:,0:4] = np.copy(position_N)
        truth[:,4:7] = np.copy(velocity_N[:,1:])

        centerBias = np.copy(circleCenters)
        radBias = np.copy(circleRadii)

        switchIdx = 0

        # Rmars = 3396.19*1E3
        Rmoon = self.masterSim.get_DynModel().gravFactory.gravBodies['moon'].radEquator
        #test
        # print("Rmoon =", Rmoon)
        # distances = np.linalg.norm(position_N[:, 1:4], axis=1)
        # print("Minimum spacecraft-Moon distance [km]:",np.min(distances) / 1e3)
        # print("Maximum spacecraft-Moon distance [km]:",np.max(distances) / 1e3)
        # print("First spacecraft-Moon distance [km]:",distances[0] / 1e3)
        #test
        
        for j in range(len(stateError[:, 0])):
            if stateError[j, 0] in navState[:, 0]:
                stateError[j, 1:4] -= navState[j - switchIdx, 1:4]
                stateError[j, 4:] -= navState[j - switchIdx, 4:]
            else:
                stateError[j, 1:] = np.full(NUM_STATES, np.nan)
                switchIdx += 1
        for i in range(len(circleCenters[:,0])):
            #if circleCenters[i,1:].any() > 1E-8 or circleCenters[i,1:].any() < -1E-8:
            if np.any(np.abs(circleCenters[i, 1:]) > 1E-8):
                trueR_C[i, 1:] = np.dot(np.dot(dcm_CB, rbk.MRP2C(sigma_BN[i + switchIdx, 1:4])),
                                            position_N[i + switchIdx, 1:4])
                trueRhat_C[i,1:] = np.dot(np.dot(dcm_CB, rbk.MRP2C(sigma_BN[i +switchIdx, 1:4])) ,position_N[i +switchIdx, 1:4])/np.linalg.norm(position_N[i +switchIdx, 1:4])
                #test
                # print("DEBUG i =", i)
                # print("position_N =", position_N[i,1:4])
                # print("distance =", np.linalg.norm(position_N[i,1:4]))
                # print("Rmoon/distance =", Rmoon/np.linalg.norm(position_N[i,1:4]))
                # print("arcsin =", np.arcsin(Rmoon/np.linalg.norm(position_N[i,1:4])))
                # print("focal =", focal)
                # print("pixelSize =", pixelSize)
                #test
                #trueCircles[i,3] = focal*np.tan(np.arcsin(Rmars/np.linalg.norm(position_N[i,1:4])))/pixelSize[0]
                trueCircles[i,3] = focal*np.tan(np.arcsin(Rmoon/np.linalg.norm(position_N[i,1:4])))/pixelSize[0]
                
                #test
                # print("trueR_C =", trueR_C[i,1:])
                # print("trueRhat_C BEFORE =", trueRhat_C[i,1:])
                # print("trueCircles radius =", trueCircles[i,3])
                #test
                
                trueRhat_C[i,1:] *= focal/trueRhat_C[i,3]
            
                #test
                # print("trueRhat_C AFTER =", trueRhat_C[i,1:])
                #test
                
                trueCircles[i, 1] = trueRhat_C[i, 1] / pixelSize[0] + sizeOfCam[0]/2 - 0.5
                trueCircles[i, 2] = trueRhat_C[i, 2] / pixelSize[1] + sizeOfCam[1]/2 - 0.5

                #test
                # print("trueCircles =", trueCircles[i,1:])
                #test
                
                if self.filterUse == "bias":
                    centerBias[i,1:3] = np.round(navState[i, 7:9])
                    radBias[i,1] = np.round(navState[i, -1])
                if self.filterUse == "relOD":
                    measError[i, 1:4] = position_N[i +switchIdx, 1:4] - measPos[i, 1:4]
                    measError_C[i, 4] = np.linalg.norm(position_N[i +switchIdx, 1:4]) - np.linalg.norm(r_C[i, 1:4])
                    measError_C[i, 1:4] = trueRhat_C[i,1:] - r_C[i, 1:4]/np.linalg.norm(r_C[i, 1:4])
            else:
                if self.filterUse == "relOD":
                    measCovar[i,1:] = np.full(3*3, np.nan)
                    covar_C[i, 1:] = np.full(3 * 3, np.nan)
        navCovarLong[switchIdx:,:] = np.copy(navCovar)

        BSK_plt.plot_TwoOrbits(position_N[switchIdx:,:], measPos)
        BSK_plt.diff_vectors(trueR_C, r_C, validCircle, "Circ")
        BSK_plt.nav_percentages(truth[switchIdx:,:], navState, navCovar, validCircle, "Circ")

        BSK_plt.plot_cirlces(circleCenters, circleRadii, validCircle, sizeOfCam)
        BSK_plt.plotStateCovarPlot(stateError, navCovarLong)
        if self.filterUse == "bias":
            circleCenters[i,1:] += centerBias[i,1:]
            circleRadii[i,1:] += radBias[i,1:]
            BSK_plt.plotPostFitResiduals(navPostFits, pixCovar)
        
        #test
        # print("trueCircles shape:", np.asarray(trueCircles).shape)
        # print("trueCircles first 5 rows:")
        # print(np.asarray(trueCircles)[:5])

        # print("circleRadii shape:", np.asarray(circleRadii).shape)
        # print("circleRadii first 5 rows:")
        # print(np.asarray(circleRadii)[:5])
        #test
        
        BSK_plt.imgProcVsExp(trueCircles, circleCenters, circleRadii, np.array(sizeOfCam))
        if self.filterUse == "relOD":
            BSK_plt.plotPostFitResiduals(navPostFits, measCovar)
        figureList = {}
        if showPlots:
            BSK_plt.show_all_plots()
        else:
            fileName = os.path.basename(os.path.splitext(__file__)[0])
            figureNames = ["attitudeErrorNorm", "rwMotorTorque", "rateError", "rwSpeed"]
            figureList = BSK_plt.save_all_plots(fileName, figureNames)

        return figureList

# Old averaging flash detector (imageFlashDetectionAvg): off for a clean output
USE_BASELINE_DETECTOR = False


def run(showPlots, simTime=None):

    # Instantiate base simulation
    CAMERA_FPS = 30                                     # NELIOTA uses 30 fps
    FRAME_S = round(1e9 / CAMERA_FPS) * 1e-9            # one camera frame, whole ns
    # Dynamics, camera and flight software all step once per camera frame
    # (houghCircles only uses an image taken at the current FSW time)
    TheBSKSim = BSKSim(fswRate=FRAME_S, dynRate=FRAME_S, cameraRate=FRAME_S)
    TheBSKSim.useBaselineDetector = USE_BASELINE_DETECTOR
    TheBSKSim.set_DynModel(BSK_OpNavDynamics)
    TheBSKSim.set_FswModel(BSK_OpNavFsw)

    # Configure a scenario in the base simulation
    TheScenario = scenario_OpNav(TheBSKSim, showPlots)
    TheScenario.filterUse = "relOD"
    TheScenario.log_outputs()
    TheScenario.configure_initial_conditions()

    TheBSKSim.get_DynModel().cameraMod.saveImages = 1
    # liveStream is used for viewing the spacecraft as it navigates
    TheBSKSim.get_DynModel().vizInterface.noDisplay = False
    TheBSKSim.get_DynModel().vizInterface.liveStream = True

    # Launch Vizard
    dyn = TheBSKSim.get_DynModel()
    print("\n--- CAMERA / VIZARD STARTUP DIAGNOSTICS ---")
    print("Camera 1 renderRate [ns]:", dyn.cameraMod.renderRate)
    print("Camera 2 renderRate [ns]:", dyn.cameraMod2.renderRate)
    print("Vizard noDisplay:", dyn.vizInterface.noDisplay)
    print("Vizard liveStream:", dyn.vizInterface.liveStream)

    print("MARKER A: launching Vizard")
    TheScenario.run_vizard("-directComm")
    print("MARKER B: Vizard launched")

    # Configure FSW mode
    TheScenario.masterSim.modeRequest = 'prepOpNav'

    # Initialize simulation
    TheBSKSim.InitializeSimulation()

    # Initial OpNav preparation phase
    simulationTime = macros.min2nano(3.)
    TheBSKSim.ConfigureStopTime(simulationTime)

    print('Starting Execution')
    t1 = time.time()

    TheBSKSim.ExecuteSimulation()

    # Switch to relative orbit determination
    if TheScenario.filterUse == "bias":
        TheScenario.masterSim.modeRequest = 'OpNavAttODB'

    if TheScenario.filterUse == "relOD":
        TheScenario.masterSim.modeRequest = 'OpNavAttOD'

    if simTime != None:
        simulationTime = macros.min2nano(simTime)
    else:
        simulationTime = macros.min2nano(5)

    TheBSKSim.ConfigureStopTime(simulationTime)
    TheBSKSim.ExecuteSimulation()

    # Inspect camera and Vizard image messages
    cam = TheBSKSim.get_DynModel().cameraMod
    viz = TheBSKSim.get_DynModel().vizInterface

    incoming = viz.opnavImageOutMsgs[0].read()

    print("\n--- VIZARD IMAGE MESSAGE ---")
    print("valid:", incoming.valid)
    print("timeTag:", incoming.timeTag)
    print("imageBufferLength:", incoming.imageBufferLength)

    outgoing = cam.imageOutMsg.read()

    print("\n--- CAMERA OUTPUT MESSAGE ---")
    print("valid:", outgoing.valid)
    print("timeTag:", outgoing.timeTag)
    print("imageBufferLength:", outgoing.imageBufferLength)

    t2 = time.time()
    print('Finished Execution in ', t2-t1,
          ' seconds. Post-processing results')

    # Terminate Vizard and show plots
    figureList = TheScenario.end_scenario()

    return figureList

if __name__ == "__main__":
    run(True)
