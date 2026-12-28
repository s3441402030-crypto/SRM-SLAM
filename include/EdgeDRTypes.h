#pragma once

#include <vector>

#include <Eigen/Core>
#include "sophus/se3.hpp"

namespace ORB_SLAM3
{

enum class FeatureReliabilityLabel : unsigned char
{
    STATIC_FEATURE = 0,
    DYNAMIC_FOREGROUND = 1,
    UNCERTAIN_BOUNDARY = 2,
    INVALID_DEPTH_FEATURE = 3,
    OUTSIDE_BOX = 4
};

struct YoloBox
{
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float conf = 0.0f;
    int cls = -1;
};

struct Box3DSample
{
    std::vector<Eigen::Vector3f> points_cam;
};

struct SemanticResult
{
    int frame_id = -1;
    double timestamp = 0.0;
    std::vector<YoloBox> boxes;
    std::vector<Box3DSample> box_samples;
    Sophus::SE3f Tcw;
    bool has_pose = false;
    bool valid = false;
    double yolo_time_ms = 0.0;
};

} // namespace ORB_SLAM3
