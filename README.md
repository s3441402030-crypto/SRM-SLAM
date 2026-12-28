# SRM-SLAM

Source snapshot for RGB-D camera pose estimation in dynamic scenes. The full configuration combines directional constraints on high-risk observations with map point reliability, quarantine and recovery.

## Version and scope

The core is the `tracking_cap_full_20261009` preset in `include/SRMExperimentConfig.h`. The five files in the A/B ablation reference snapshot match this core byte for byte. The RGB-D example entry point was recovered separately from a later server backup. The four model paths in `src/YoloDetect.cpp` are relative to the working directory. Run from the project root.

In `Tracking::GrabImageRGBD`, the CPU worker constructs the frame and extracts ORB features while TensorRT runs YOLO11n-seg on the same RGB input. The two branches synchronize before semantic risk is computed. The parallel path applies to non-inertial RGB-D mask updates. The default update interval is one frame.

## Building on Linux

This snapshot needs the matching ORB-SLAM3 project dependencies. Before configuring, supply the compatible `Thirdparty/Sophus`, `Thirdparty/DBoW2` and `Thirdparty/g2o` directories. Build DBoW2 first so that `Thirdparty/DBoW2/lib/libDBoW2.so` is available. The top-level CMake project adds g2o.

The build expects C++17, CMake 3.10 or newer, OpenCV 4.5.4, Eigen3, Pangolin, CUDA, TensorRT, Boost.Serialization and OpenSSL. Check the CUDA and TensorRT paths in CMakeLists.txt for your installation.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rgbd_tum -j4
```

Provide a compatible ORB vocabulary, camera settings, RGB-D sequence and association file. Place the YOLO11n-seg ONNX model and COCO label file in `model/yolo11n-seg.onnx` and `model/coco.names`. Preparing the FP16 engine requires Python with `onnx` and `onnxconverter_common`, plus TensorRT's `trtexec`.

```sh
./Examples/RGB-D/rgbd_tum /path/to/ORBvoc.txt /path/to/camera.yaml /path/to/sequence /path/to/associations.txt
```

This source snapshot has not been rebuilt or benchmarked as a standalone checkout. Model weights, datasets, binaries and the live camera GUI are distributed separately from this source tree.

## Attribution

Based on [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) by Campos et al. The original source notices are retained. See [LICENSE](LICENSE) for the GNU GPL v3 text. External dependencies and model files have their own licensing terms.
