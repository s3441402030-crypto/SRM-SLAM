#include <YoloDetect.h>
#include "YoloMaskDecode.h"
#include "SRMExperimentSupport.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>
#include <stdexcept>

using namespace std;

namespace
{
class TRTLogger : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        if(severity <= Severity::kWARNING)
            std::cout << "[TensorRT] " << msg << std::endl;
    }
};

TRTLogger gLogger;

nvinfer1::IRuntime* gRuntime = nullptr;
nvinfer1::ICudaEngine* gEngine = nullptr;
nvinfer1::IExecutionContext* gContext = nullptr;

std::string gOnnxPath = "model/yolo11n-seg.onnx";
std::string gFp16OnnxPath = "model/yolo11n-seg-fp16.onnx";
std::string gEnginePath = "model/yolo11n-seg-fp16.engine";
std::string gCocoPath = "model/coco.names";

bool FileExists(const std::string& path)
{
    struct stat buffer;
    return stat(path.c_str(), &buffer) == 0;
}

size_t Volume(const nvinfer1::Dims& dims)
{
    size_t v = 1;
    for(int i = 0; i < dims.nbDims; ++i)
        v *= (dims.d[i] > 0 ? dims.d[i] : 1);
    return v;
}

bool RunCommand(const std::string& cmd)
{
    int ret = std::system(cmd.c_str());
    return ret == 0;
}

bool ConvertOnnxToFp16()
{
    if(FileExists(gFp16OnnxPath))
    {
        return true;
    }

    std::stringstream ss;
    ss << "python3 - <<'PY'\n"
       << "import onnx\n"
       << "from onnxconverter_common import float16\n"
       << "model = onnx.load('" << gOnnxPath << "')\n"
       << "model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)\n"
       << "onnx.save(model_fp16, '" << gFp16OnnxPath << "')\n"
       << "print('saved fp16 onnx:', '" << gFp16OnnxPath << "')\n"
       << "PY";

    return RunCommand(ss.str());
}

bool BuildEngine()
{
    if(FileExists(gEnginePath))
    {
        return true;
    }

    if(!FileExists(gOnnxPath))
    {
        std::cerr << "[YOLO-TRT] ONNX not found: " << gOnnxPath << std::endl;
        return false;
    }

    if(!ConvertOnnxToFp16())
    {
        std::cerr << "[YOLO-TRT] Failed to convert ONNX to FP16." << std::endl;
        return false;
    }

    if(!FileExists(gFp16OnnxPath))
    {
        std::cerr << "[YOLO-TRT] FP16 ONNX not found after conversion." << std::endl;
        return false;
    }

    std::stringstream cmd;
    cmd << "trtexec"
        << " --onnx=" << gFp16OnnxPath
        << " --saveEngine=" << gEnginePath
        << " --memPoolSize=workspace:4096";

    if(!RunCommand(cmd.str()))
    {
        std::cerr << "[YOLO-TRT] trtexec failed." << std::endl;
        return false;
    }

    return FileExists(gEnginePath);
}

bool LoadEngine()
{
    std::ifstream file(gEnginePath, std::ios::binary);
    if(!file.good())
    {
        std::cerr << "[YOLO-TRT] Cannot open engine: " << gEnginePath << std::endl;
        return false;
    }

    file.seekg(0, file.end);
    size_t size = file.tellg();
    file.seekg(0, file.beg);

    std::vector<char> engineData(size);
    file.read(engineData.data(), size);
    file.close();

    gRuntime = nvinfer1::createInferRuntime(gLogger);
    if(!gRuntime)
    {
        std::cerr << "[YOLO-TRT] createInferRuntime failed." << std::endl;
        return false;
    }

    gEngine = gRuntime->deserializeCudaEngine(engineData.data(), size);
    if(!gEngine)
    {
        std::cerr << "[YOLO-TRT] deserializeCudaEngine failed." << std::endl;
        return false;
    }

    gContext = gEngine->createExecutionContext();
    if(!gContext)
    {
        std::cerr << "[YOLO-TRT] createExecutionContext failed." << std::endl;
        return false;
    }

    std::cout << "[YOLO-TRT] Engine loaded: " << gEnginePath << std::endl;
    return true;
}

struct Det
{
    float x1, y1, x2, y2;
    float conf;
    int cls;
    std::vector<float> maskCoef;
};

float IoU(const Det& a, const Det& b)
{
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);

    float w = std::max(0.0f, xx2 - xx1);
    float h = std::max(0.0f, yy2 - yy1);
    float inter = w * h;

    float areaA = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    float areaB = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);

    return inter / std::max(1e-6f, areaA + areaB - inter);
}

std::vector<Det> NMS(std::vector<Det>& dets, float iouThres)
{
    std::sort(dets.begin(), dets.end(),
              [](const Det& a, const Det& b){ return a.conf > b.conf; });

    std::vector<Det> keep;
    std::vector<int> removed(dets.size(), 0);

    for(size_t i = 0; i < dets.size(); ++i)
    {
        if(removed[i])
            continue;

        keep.push_back(dets[i]);

        for(size_t j = i + 1; j < dets.size(); ++j)
        {
            if(removed[j])
                continue;

            if(dets[i].cls == dets[j].cls && IoU(dets[i], dets[j]) > iouThres)
                removed[j] = 1;
        }
    }

    return keep;
}

} // namespace

YoloDetection::YoloDetection()
{
    if(!BuildEngine())
    {
        throw std::runtime_error("Failed to prepare YOLO TensorRT engine; refusing unmasked evaluation");
    }
    else if(!LoadEngine())
    {
        throw std::runtime_error("Failed to load YOLO TensorRT engine; refusing unmasked evaluation");
    }
    else
    {
        std::cout << "[YOLO-TRT] TensorRT FP16 engine ready." << std::endl;
    }

    std::ifstream f(gCocoPath);
    std::string name;
    while(std::getline(f, name))
    {
        // Preserve the class index even if a malformed names file has a
        // blank entry; skipping a line would shift every subsequent label.
        const std::string::size_type last = name.find_last_not_of(" \t\r\n");
        if(last == std::string::npos)
            name.clear();
        else
        {
            const std::string::size_type first = name.find_first_not_of(" \t\r\n");
            name = name.substr(first, last - first + 1);
        }
        mClassnames.push_back(name);
    }

    if(mClassnames.size()!=80 || mClassnames[0]!="person" || mClassnames[63]!="laptop")
        throw std::runtime_error("Expected the original 80-class COCO names with person=0 and laptop=63");

    // Keep the actual candidates from the supplied Desktop detector.
    mvDynamicNames = {"person", "laptop"};

    mbShowMaskWindow = false;
    mMaskWindowName = "YOLO Dynamic Mask";

    mCudaStream = nullptr;
    mbCudaStreamReady = false;
    mbTRTBufferReady = false;
    mInputIndex = -1;

    cudaError_t err = cudaStreamCreate(&mCudaStream);
    if(err == cudaSuccess)
        mbCudaStreamReady = true;
}


void YoloDetection::InitTRTBuffers()
{
    if(mbTRTBufferReady) return;
    if(!gEngine || !gContext) throw std::runtime_error("TensorRT engine/context unavailable");
    if(!mbCudaStreamReady) {
        const cudaError_t error=cudaStreamCreate(&mCudaStream);
        if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
        mbCudaStreamReady=true;
    }
    const int count=gEngine->getNbIOTensors();
    mDeviceBuffers.assign(count,nullptr);
    mDeviceBufferSizes.assign(count,0);
    mHostOutputs.resize(count); // INDEXED BY ENGINE TENSOR, not output ordinal.
    mTensorNames.clear(); mOutputIndices.clear(); mInputIndex=-1;
    try {
        for(int i=0;i<count;++i) {
            const char* name=gEngine->getIOTensorName(i);
            mTensorNames.push_back(name);
            if(gEngine->getTensorLocation(name)!=nvinfer1::TensorLocation::kDEVICE ||
               gEngine->getTensorDataType(name)!=nvinfer1::DataType::kFLOAT ||
               gEngine->getTensorFormat(name)!=nvinfer1::TensorFormat::kLINEAR)
                throw std::runtime_error("This FP16-compute adapter requires device FP32 input/output tensors");
            if(gEngine->getTensorIOMode(name)==nvinfer1::TensorIOMode::kINPUT) {
                if(mInputIndex>=0) throw std::runtime_error("Expected one image input");
                mInputIndex=i;
                auto dims=gEngine->getTensorShape(name);
                if(dims.nbDims!=4) throw std::runtime_error("Expected NCHW input");
                const int expected[4]={1,3,640,640};
                for(int j=0;j<4;++j) {
                    if(dims.d[j]>0 && dims.d[j]!=expected[j])
                        throw std::runtime_error("Engine input must be 1x3x640x640");
                    dims.d[j]=expected[j];
                }
                if(!gContext->setInputShape(name,dims)) throw std::runtime_error("setInputShape failed");
            } else mOutputIndices.push_back(i);
        }
        if(mInputIndex<0 || mOutputIndices.size()!=2) throw std::runtime_error("Expected image input plus prediction/prototype outputs");
        for(int i=0;i<count;++i) {
            const auto dims=gContext->getTensorShape(mTensorNames[i].c_str());
            for(int j=0;j<dims.nbDims;++j) if(dims.d[j]<=0)
                throw std::runtime_error("Unresolved or empty tensor dimensions");
            if(dims.nbDims<=0) throw std::runtime_error("Missing tensor dimensions");
            const size_t volume=Volume(dims);
            mDeviceBufferSizes[i]=volume*sizeof(float);
            const cudaError_t error=cudaMalloc(&mDeviceBuffers[i],mDeviceBufferSizes[i]);
            if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
            if(!gContext->setTensorAddress(mTensorNames[i].c_str(),mDeviceBuffers[i]))
                throw std::runtime_error("setTensorAddress failed");
            if(i!=mInputIndex) mHostOutputs[i].resize(volume);
        }
        mbTRTBufferReady=true;
    } catch(...) { ReleaseTRTBuffers(); throw; }
}

void YoloDetection::ReleaseTRTBuffers()
{
    if(mCudaStream && mbCudaStreamReady) cudaStreamSynchronize(mCudaStream);
    for(void*& p:mDeviceBuffers)
    {
        if(p)
        {
            cudaFree(p);
            p=nullptr;
        }
    }

    if(mCudaStream && mbCudaStreamReady)
    {
        cudaStreamDestroy(mCudaStream);
        mCudaStream=nullptr;
    }
    mbCudaStreamReady=false;
    mbTRTBufferReady=false;
    mInputIndex=-1;
    mDeviceBuffers.clear(); mDeviceBufferSizes.clear(); mHostOutputs.clear();
    mTensorNames.clear(); mOutputIndices.clear();
}

YoloDetection::~YoloDetection()
{
    ReleaseTRTBuffers();
    try
    {
        if(!mMaskWindowName.empty())
            cv::destroyWindow(mMaskWindowName);
    }
    catch(const cv::Exception&)
    {
    }

    if(gContext)
    {
        delete gContext;
        gContext = nullptr;
    }

    if(gEngine)
    {
        delete gEngine;
        gEngine = nullptr;
    }

    if(gRuntime)
    {
        delete gRuntime;
        gRuntime = nullptr;
    }
}

void YoloDetection::SetMaskVisualization(bool show)
{
    mbShowMaskWindow = show;

    if(!mbShowMaskWindow && !mMaskWindowName.empty())
    {
        try
        {
            cv::destroyWindow(mMaskWindowName);
        }
        catch(const cv::Exception&)
        {
        }
    }
}

bool YoloDetection::IsMaskVisualizationEnabled() const
{
    return mbShowMaskWindow;
}

void YoloDetection::ShowMaskWindow()
{
    if(!mbShowMaskWindow)
        return;

    if(mRGB.empty() || mDynamicMask.empty())
        return;

    cv::Mat imgBGR;
    if(mRGB.channels() == 1)
        cv::cvtColor(mRGB, imgBGR, cv::COLOR_GRAY2BGR);
    else if(mRGB.channels() == 4)
        cv::cvtColor(mRGB, imgBGR, cv::COLOR_BGRA2BGR);
    else
        imgBGR = mRGB.clone();

    cv::Mat mask;
    if(mDynamicMask.size() != imgBGR.size())
        cv::resize(mDynamicMask, mask, imgBGR.size(), 0, 0, cv::INTER_NEAREST);
    else
        mask = mDynamicMask.clone();

    if(mask.type() != CV_8UC1)
        mask.convertTo(mask, CV_8UC1);

    cv::Mat overlay = imgBGR.clone();
    overlay.setTo(cv::Scalar(0, 0, 255), mask);

    cv::Mat vis;
    cv::addWeighted(imgBGR, 0.70, overlay, 0.30, 0.0, vis);

    double ratio = 100.0 * cv::countNonZero(mask) /
                   static_cast<double>(std::max(1, mask.rows * mask.cols));

    char text[160];
    std::snprintf(text, sizeof(text), "Dynamic mask: %.2f%%   Press M to close", ratio);

    cv::putText(vis, text, cv::Point(20, 35), cv::FONT_HERSHEY_SIMPLEX,
                0.8, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);

    try
    {
        cv::namedWindow(mMaskWindowName, cv::WINDOW_NORMAL);
        cv::imshow(mMaskWindowName, vis);

        int key = cv::waitKey(1) & 0xFF;
        if(key == 'm' || key == 'M')
        {
            mbShowMaskWindow = false;
            cv::destroyWindow(mMaskWindowName);
        }
    }
    catch(const cv::Exception& e)
    {
        std::cerr << "[YOLO-TRT] OpenCV GUI error: " << e.what() << std::endl;
    }
}

void YoloDetection::ClearResult()
{
    mvPersonArea.clear();
    mvDynamicArea.clear();
    mmDetectMap.clear();
    mDynamicMask.release();
}

cv::Mat YoloDetection::GetDynamicMask() const
{
    if(mDynamicMask.empty())
        return cv::Mat();

    return mDynamicMask.clone();
}

bool YoloDetection::Detect()
{
    if(mRGB.empty())
    {
        std::cout << "Read RGB failed!" << std::endl;
        return false;
    }

    if(!gEngine || !gContext)
    {
        std::cerr << "[YOLO-TRT] Engine/context not ready." << std::endl;
        return false;
    }

    ClearResult();
    mDynamicMask = cv::Mat::zeros(mRGB.rows, mRGB.cols, CV_8UC1);

    cv::Mat imgBGR;
    if(mRGB.channels() == 1)
        cv::cvtColor(mRGB, imgBGR, cv::COLOR_GRAY2BGR);
    else if(mRGB.channels() == 4)
        cv::cvtColor(mRGB, imgBGR, cv::COLOR_BGRA2BGR);
    else
        imgBGR = mRGB; // Read-only input; letterbox writes into a separate image.

    constexpr int kInputWidth = 640;
    constexpr int kInputHeight = 640;

    // Preserve the camera aspect ratio.  Directly stretching a 640x480 RGB-D
    // frame to 640x640 deforms people and small carried objects and makes both
    // the boxes and the segmentation masks less stable.
    cv::Mat img;
    const float inputScale = letterbox(
        imgBGR, img, std::vector<int>{kInputHeight, kInputWidth});
    const int resizedWidth = std::min(
        kInputWidth, static_cast<int>(std::round(imgBGR.cols * inputScale)));
    const int resizedHeight = std::min(
        kInputHeight, static_cast<int>(std::round(imgBGR.rows * inputScale)));
    const int padLeft = static_cast<int>(std::round(
        (kInputWidth - resizedWidth) / 2.0f - 0.1f));
    const int padTop = static_cast<int>(std::round(
        (kInputHeight - resizedHeight) / 2.0f - 0.1f));
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);

    mInputHost.resize(1 * 3 * kInputHeight * kInputWidth);
    std::vector<float>& inputData = mInputHost;

    int index = 0;
    for(int c = 0; c < 3; ++c)
    {
        for(int y = 0; y < kInputHeight; ++y)
        {
            for(int x = 0; x < kInputWidth; ++x)
            {
                inputData[index++] = img.at<cv::Vec3b>(y, x)[c] / 255.0f;
            }
        }
    }

#if NV_TENSORRT_MAJOR >= 10
    InitTRTBuffers(); // First frame only: allocations and tensor binding.
    const auto& tensorNames=mTensorNames;
    const auto& outputIdxs=mOutputIndices;
    auto& hostOutputs=mHostOutputs;
    if(mInputIndex<0 || inputData.size()*sizeof(float)!=mDeviceBufferSizes[mInputIndex])
        throw std::runtime_error("TensorRT image buffer size mismatch");
    const auto requireCuda=[](cudaError_t error) {
        if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    };
    requireCuda(cudaMemcpyAsync(mDeviceBuffers[mInputIndex],inputData.data(),
                mDeviceBufferSizes[mInputIndex],cudaMemcpyHostToDevice,mCudaStream));
    if(!gContext->enqueueV3(mCudaStream)) {
        cudaStreamSynchronize(mCudaStream);
        throw std::runtime_error("TensorRT enqueueV3 failed; no stale mask is permitted");
    }
    for(int index:outputIdxs)
        requireCuda(cudaMemcpyAsync(hostOutputs[index].data(),mDeviceBuffers[index],
                    mDeviceBufferSizes[index],cudaMemcpyDeviceToHost,mCudaStream));
    requireCuda(cudaStreamSynchronize(mCudaStream)); // Before CPU decode consumes the outputs.

    // TensorRT does not guarantee a stable output enumeration order across
    // rebuilt engines.  Identify the prediction and mask-prototype outputs by
    // shape instead of assuming output 0/1.
    int predTensorIdx = -1;
    int protoTensorIdx = -1;
    for(const int idxOut : outputIdxs)
    {
        const nvinfer1::Dims dims =
            gContext->getTensorShape(tensorNames[idxOut].c_str());
        if(dims.nbDims == 4)
        {
            protoTensorIdx = idxOut;
        }
        else if(dims.nbDims == 3)
        {
            const bool predictionLayout =
                dims.d[0] == 1 && dims.d[1] > 4 && dims.d[2] > dims.d[1];
            if(predictionLayout)
                predTensorIdx = idxOut;
            else
                protoTensorIdx = idxOut;
        }
    }

    if(predTensorIdx < 0 || protoTensorIdx < 0)
    {
        std::cerr << "[YOLO-TRT] Cannot identify prediction/prototype outputs by shape."
                  << std::endl;
        return false;
    }

    nvinfer1::Dims predDims = gContext->getTensorShape(tensorNames[predTensorIdx].c_str());
    nvinfer1::Dims protoDims = gContext->getTensorShape(tensorNames[protoTensorIdx].c_str());

    std::vector<float>& pred = hostOutputs[predTensorIdx];
    std::vector<float>& proto = hostOutputs[protoTensorIdx];

#else
    std::cerr << "[YOLO-TRT] This code requires TensorRT 10/11 enqueueV3 API." << std::endl;
    return false;
#endif

    int nc = static_cast<int>(mClassnames.size());
    if(nc <= 0)
        nc = 80;

    int no = 0;
    int numAnchors = 0;

    if(predDims.nbDims == 3)
    {
        no = predDims.d[1];
        numAnchors = predDims.d[2];
    }
    else
    {
        std::cerr << "[YOLO-TRT] Unexpected prediction dims." << std::endl;
        return false;
    }

    int nm = no - 4 - nc;
    if(nm <= 0)
    {
        std::cerr << "[YOLO-TRT] No mask coefficients found. no=" << no << " nc=" << nc << std::endl;
        return false;
    }

    int protoC = 0;
    int protoH = 0;
    int protoW = 0;

    if(protoDims.nbDims == 4)
    {
        protoC = protoDims.d[1];
        protoH = protoDims.d[2];
        protoW = protoDims.d[3];
    }
    else if(protoDims.nbDims == 3)
    {
        protoC = protoDims.d[0];
        protoH = protoDims.d[1];
        protoW = protoDims.d[2];
    }
    else
    {
        std::cerr << "[YOLO-TRT] Unexpected proto dims." << std::endl;
        return false;
    }

    const float confThres = 0.4f;
    const float iouThres = 0.5f;

    std::vector<Det> dets;

    for(int a = 0; a < numAnchors; ++a)
    {
        float cx = pred[0 * numAnchors + a];
        float cy = pred[1 * numAnchors + a];
        float w  = pred[2 * numAnchors + a];
        float h  = pred[3 * numAnchors + a];

        float bestConf = 0.0f;
        int bestCls = -1;

        for(int c = 0; c < nc; ++c)
        {
            float conf = pred[(4 + c) * numAnchors + a];
            if(conf > bestConf)
            {
                bestConf = conf;
                bestCls = c;
            }
        }

        if(bestConf < confThres)
            continue;

        if(bestCls < 0 || bestCls >= static_cast<int>(mClassnames.size()))
            continue;

        std::string clsName = mClassnames[bestCls];
        if(std::count(mvDynamicNames.begin(), mvDynamicNames.end(), clsName) == 0)
            continue;

        Det d;
        d.x1 = cx - w / 2.0f;
        d.y1 = cy - h / 2.0f;
        d.x2 = cx + w / 2.0f;
        d.y2 = cy + h / 2.0f;
        d.conf = bestConf;
        d.cls = bestCls;
        d.maskCoef.resize(nm);

        for(int k = 0; k < nm; ++k)
            d.maskCoef[k] = pred[(4 + nc + k) * numAnchors + a];

        dets.push_back(d);
    }

    dets = NMS(dets, iouThres);

    cv::Rect imageRect(0, 0, mRGB.cols, mRGB.rows);

 for(const Det& d : dets)
{
    int left = std::max(0, std::min(mRGB.cols,
                    static_cast<int>(std::floor((d.x1 - padLeft) / inputScale))));

    int top = std::max(0, std::min(mRGB.rows,
                   static_cast<int>(std::floor((d.y1 - padTop) / inputScale))));

    int right = std::max(0, std::min(mRGB.cols,
                     static_cast<int>(std::ceil((d.x2 - padLeft) / inputScale))));

    int bottom = std::max(0, std::min(mRGB.rows,
                      static_cast<int>(std::ceil((d.y2 - padTop) / inputScale))));


    cv::Rect2i detectArea(left, top,
                          right-left,
                          bottom-top);

    detectArea = detectArea & imageRect;


    if(detectArea.area() <= 0)
        continue;

    const std::string &className = mClassnames[d.cls];
    mvDynamicArea.push_back(detectArea);
    mmDetectMap[className].push_back(detectArea);
    if(className == "person")
        mvPersonArea.push_back(detectArea);


    // ===============================
    // mask decode buffer
    // ===============================

    mMaskDecodeBuffer.create(protoH, protoW, CV_32FC1);

    cv::Mat& maskSmall = mMaskDecodeBuffer;


    YoloDecodeMaskProbabilities(maskSmall.ptr<float>(),proto.data(),d.maskCoef.data(),
        std::min(nm,protoC),std::size_t(protoH)*std::size_t(protoW));



    // ===============================
    // resize to network size
    // ===============================

    cv::Mat& mask640 = mMask640Buffer;

    cv::resize(
        maskSmall,
        mask640,
        cv::Size(kInputWidth, kInputHeight),
        0,
        0,
        cv::INTER_LINEAR
    );



    // ===============================
    // 关键修改：
    // YOLO mask -> 原始RGB尺寸
    // ===============================

    cv::Mat& probabilityOri = mProbabilityBuffer;
    const cv::Rect networkRect(0, 0, kInputWidth, kInputHeight);
    const cv::Rect contentRect =
        (cv::Rect(padLeft, padTop, resizedWidth, resizedHeight) & networkRect);
    if(contentRect.area() <= 0)
        continue;

    // Remove letterbox padding, then resample the probability field before
    // thresholding. Thresholding at network resolution and resizing a binary
    // mask creates aliasing along instance boundaries.
    cv::resize(
        mask640(contentRect),
        probabilityOri,
        cv::Size(mRGB.cols,mRGB.rows),
        0,
        0,
        cv::INTER_LINEAR
    );

    // Threshold and fuse only the instance ROI. Keep the original two-stage
    // probability resize (and its pixel alignment) exactly as in v6.
    cv::Mat& instanceMask = mMaskBinaryBuffer;
    cv::threshold(probabilityOri(detectArea), mThresholdBuffer, 0.5, 255, cv::THRESH_BINARY);
    mThresholdBuffer.convertTo(instanceMask, CV_8UC1);
    if(SRMExperiment::kSemanticCloseRadius > 0)
    {
        const int r = SRMExperiment::kSemanticCloseRadius;
        static const cv::Mat kernel = cv::getStructuringElement(
            cv::MORPH_ELLIPSE, cv::Size(2*r+1, 2*r+1));
        // Pad each instance separately so a crop touching its box edge is not
        // eroded and neighboring detections cannot join during closing.
        cv::copyMakeBorder(instanceMask, mInstanceMaskBuffer, r, r, r, r,
                           cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar(0));
        cv::morphologyEx(mInstanceMaskBuffer, mInstanceMaskBuffer, cv::MORPH_CLOSE,
                         kernel, cv::Point(-1,-1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));
        const cv::Mat closed = mInstanceMaskBuffer(
            cv::Rect(r, r, instanceMask.cols, instanceMask.rows));
        // Preserve all original positive pixels, including image/box borders.
        cv::bitwise_or(instanceMask, closed, instanceMask);
    }
    cv::Mat destination = mDynamicMask(detectArea);
    cv::bitwise_or(destination, instanceMask, destination);

}

    ShowMaskWindow();

    return true;
}

float YoloDetection::generate_scale(cv::Mat& image, const std::vector<int>& target_size)
{
    int origin_w = image.cols;
    int origin_h = image.rows;

    int target_h = target_size[0];
    int target_w = target_size[1];

    float ratio_h = static_cast<float>(target_h) / static_cast<float>(origin_h);
    float ratio_w = static_cast<float>(target_w) / static_cast<float>(origin_w);

    return std::min(ratio_h, ratio_w);
}

float YoloDetection::letterbox(cv::Mat &input_image,
                               cv::Mat &output_image,
                               const std::vector<int> &target_size)
{
    if(input_image.cols == target_size[1] && input_image.rows == target_size[0])
    {
        if(input_image.data == output_image.data)
            return 1.0f;

        output_image = input_image.clone();
        return 1.0f;
    }

    float resize_scale = generate_scale(input_image, target_size);

    int new_shape_w = std::round(input_image.cols * resize_scale);
    int new_shape_h = std::round(input_image.rows * resize_scale);

    float padw = (target_size[1] - new_shape_w) / 2.0f;
    float padh = (target_size[0] - new_shape_h) / 2.0f;

    int top = std::round(padh - 0.1f);
    int bottom = std::round(padh + 0.1f);
    int left = std::round(padw - 0.1f);
    int right = std::round(padw + 0.1f);

    cv::resize(input_image, output_image,
               cv::Size(new_shape_w, new_shape_h),
               0, 0, cv::INTER_AREA);

    cv::copyMakeBorder(output_image, output_image,
                       top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(114.0, 114.0, 114.0));

    return resize_scale;
}

void YoloDetection::GetImage(cv::Mat &RGB)
{
    // Own the input as before, reusing allocation when shape/type are unchanged.
    RGB.copyTo(mRGB);
}

void YoloDetection::ClearImage()
{
    mRGB.release();
}

void YoloDetection::ClearArea()
{
    mvPersonArea.clear();
    mvDynamicArea.clear();
    mmDetectMap.clear();
    mDynamicMask.release();
}
