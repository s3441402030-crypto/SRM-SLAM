#ifndef YOLO_DETECT_H
#define YOLO_DETECT_H

#include <opencv2/opencv.hpp>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <iostream>
#include <fstream>
#include <utility>
#include <ctime>
#include <cstdio>
#include <map>
#include <vector>
#include <string>

using namespace std;

class YoloDetection
{
public:
    YoloDetection();
    ~YoloDetection();

    void GetImage(cv::Mat& RGB);
    void ClearImage();
    bool Detect();

    void ClearArea();
    void ClearResult();

    void SetMaskVisualization(bool show);
    bool IsMaskVisualizationEnabled() const;
    void ShowMaskWindow();

    cv::Mat GetDynamicMask() const;
    const cv::Mat& GetDynamicMaskRef() const { return mDynamicMask; }

    float generate_scale(cv::Mat& image, const std::vector<int>& target_size);
    float letterbox(cv::Mat &input_image,
                    cv::Mat &output_image,
                    const std::vector<int> &target_size);

public:
    cv::Mat mRGB;
    cv::Mat mDynamicMask;

    std::vector<std::string> mClassnames;
    std::vector<std::string> mvDynamicNames;

    std::vector<cv::Rect2i> mvPersonArea;
    std::vector<cv::Rect2i> mvDynamicArea;
    std::map<std::string, std::vector<cv::Rect2i>> mmDetectMap;

private:
    bool mbShowMaskWindow;
    std::string mMaskWindowName;

    // TensorRT runtime reuse resources
    cudaStream_t mCudaStream;
    bool mbCudaStreamReady;
    bool mbTRTBufferReady;
    std::vector<void*> mDeviceBuffers;
    std::vector<size_t> mDeviceBufferSizes;
    std::vector<std::string> mTensorNames;
    std::vector<std::vector<float>> mHostOutputs;
    std::vector<int> mOutputIndices;
    std::vector<float> mInputHost;
    int mInputIndex;

    // v3.2 post-process reuse buffers
    cv::Mat mMaskDecodeBuffer;
    cv::Mat mMask640Buffer;
    cv::Mat mProbabilityBuffer;
    cv::Mat mThresholdBuffer;
    cv::Mat mMaskBinaryBuffer;
    cv::Mat mInstanceMaskBuffer;

    void InitTRTBuffers();
    void ReleaseTRTBuffers();
};

#endif // YOLO_DETECT_H
