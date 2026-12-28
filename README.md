# SRM-SLAM

SRM-SLAM estimates RGB-D camera poses in dynamic scenes. It limits the combined influence of high-risk observations on pose estimation and checks whether previously isolated map points can return to tracking.

## Experimental results

These figures come from the manuscript experiments. This repository contains a source snapshot. The results have not been reproduced from a fresh checkout.

### Camera trajectories on five benchmark sequences

![ORB-SLAM3 and SRM-SLAM trajectories on three TUM RGB-D and two Bonn sequences](docs/figures/benchmark-trajectories.png)

The dashed black lines show ground truth. Each panel uses its own axis limits. The dashed red rectangle marks the region enlarged in the SRM-SLAM panel for *walking_rpy*.

### Absolute trajectory error on Bonn/crowd

![3D camera trajectories and absolute trajectory error for four methods on Bonn/crowd](docs/figures/bonn-crowd-ate.png)

Color indicates absolute trajectory error (ATE) in metres at matched camera poses. Grey segments indicate unpaired estimates.

### Mobile-platform loop

![Indoor test route and estimated trajectories in runs with and without pedestrians](docs/figures/mobile-platform-loop.png)

The platform followed a closed route in two runs, one without pedestrians and one with pedestrian crossings. The plots compare estimated horizontal trajectories. No external ground truth was available for these runs.

## Implementation

The [full configuration](include/SRMExperimentConfig.h) uses the `tracking_cap_full_20261009` preset. The [pose optimizer](src/Optimizer.cc) uses a [generalized eigenvalue bound](include/SRMPoseInformation.h) to scale the information contributed by high-risk observations. [Map point management](src/MapPoint.cc) tracks reliability and supports quarantine and recovery.

In [Tracking::GrabImageRGBD](src/Tracking.cc#L1715-L1766), a CPU worker constructs the frame and extracts ORB features while the calling thread runs YOLO11n-seg inference with TensorRT on the same image. The code waits for both branches before computing risk from the new mask. This parallel path applies to mask updates in non-inertial RGB-D mode. The default update interval is one frame.

The five files in the A/B ablation reference snapshot match the corresponding core files byte for byte. The RGB-D example entry point comes from a later server backup. The detector uses model paths relative to the working directory.

## Building on Linux

This snapshot needs the matching ORB-SLAM3 project dependencies. Before configuring, supply the compatible `Thirdparty/Sophus`, `Thirdparty/DBoW2` and `Thirdparty/g2o` directories. Build DBoW2 first so that `Thirdparty/DBoW2/lib/libDBoW2.so` is available. The top-level CMake project adds g2o.

Use a C++17 compiler, CMake 3.13 or newer for the commands below, OpenCV 4.5.4, Eigen3, Pangolin, CUDA, TensorRT 10 or 11, Boost.Serialization and OpenSSL. Check the CUDA and TensorRT paths in [CMakeLists.txt](CMakeLists.txt) for your installation. Run these commands from the project root.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rgbd_tum -j4
```

## Running an RGB-D sequence

The [detector](src/YoloDetect.cpp) expects a YOLO11n-seg model with a 1 × 3 × 640 × 640 input and two outputs (predictions and mask prototypes). The TensorRT engine must expose FP32 inputs and outputs. Put the original 80 COCO labels in `model/coco.names`, one per line. The detector uses `person` and `laptop` at zero-based indices 0 and 63.

If `model/yolo11n-seg-fp16.engine` exists, the detector loads it. Otherwise, place the original ONNX model at `model/yolo11n-seg.onnx`. The detector uses Python 3 with `onnx` and `onnxconverter_common` to prepare the FP16 ONNX file and invokes TensorRT's `trtexec` to build the engine.

Run from the project root. Supply an ORB vocabulary, a camera YAML file, an RGB-D sequence and an association file. Use one row per image pair with four whitespace-separated fields in this order: RGB timestamp, RGB path, depth timestamp, depth path. Paths are relative to the sequence directory. Omit headers and comments.

```sh
./Examples/RGB-D/rgbd_tum \
  /path/to/ORBvoc.txt /path/to/camera.yaml \
  /path/to/sequence /path/to/associations.txt
```

The [example](Examples/RGB-D/rgbd_tum.cc) enables the Pangolin viewer by default. It writes `CameraTrajectory.txt` and `KeyFrameTrajectory.txt` in the current directory. The repository excludes model weights, datasets, binaries and the live camera GUI.

## Attribution

Based on [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) by Campos et al. The original source notices are retained. See [LICENSE](LICENSE) for the GNU GPL v3 text. External dependencies and model files have their own licensing terms.
