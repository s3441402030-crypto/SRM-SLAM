#pragma once

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include "EdgeDRConfig.h"
#include "EdgeDRTypes.h"

namespace ORB_SLAM3
{

class DepthLayerReliability
{
public:
    DepthLayerReliability() = default;

    void SetDepthFactor(float depthFactor);

    float GetDepthInMeters(const cv::Mat& depth, int x, int y) const;

    void Compute(const cv::Mat& depth,
                 const std::vector<cv::KeyPoint>& keypoints,
                 const std::vector<YoloBox>& boxes,
                 std::vector<float>& featureWeights,
                 std::vector<unsigned char>& featureLabels) const;

private:
    float mDepthFactor = EdgeDRConfig::DEFAULT_DEPTH_FACTOR;

    static bool IsInsideBox(const cv::Point2f& pt, const YoloBox& box);
    static cv::Rect ClampRect(const cv::Rect& rect, int cols, int rows);
    static cv::Rect BoxToRect(const YoloBox& box);
    static float LabelWeight(FeatureReliabilityLabel label);
};

} // namespace ORB_SLAM3
