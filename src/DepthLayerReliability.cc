#include "DepthLayerReliability.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace ORB_SLAM3
{

namespace
{

bool IsValidDepth(float depth)
{
    return std::isfinite(depth) &&
           depth >= EdgeDRConfig::MIN_VALID_DEPTH_M &&
           depth <= EdgeDRConfig::MAX_VALID_DEPTH_M;
}

} // namespace

void DepthLayerReliability::SetDepthFactor(float depthFactor)
{
    if(std::isfinite(depthFactor) && depthFactor > 1.0f)
        mDepthFactor = depthFactor;
    else
        mDepthFactor = EdgeDRConfig::DEFAULT_DEPTH_FACTOR;
}

float DepthLayerReliability::GetDepthInMeters(const cv::Mat& depth, int x, int y) const
{
    if(depth.empty() || x < 0 || y < 0 || x >= depth.cols || y >= depth.rows)
        return -1.0f;

    float z = -1.0f;
    const int type = depth.type();
    if(type == CV_16UC1)
    {
        const unsigned short raw = depth.at<unsigned short>(y, x);
        if(raw == 0)
            return -1.0f;
        z = static_cast<float>(raw) / mDepthFactor;
    }
    else if(type == CV_32FC1)
    {
        z = depth.at<float>(y, x);
    }
    else if(type == CV_64FC1)
    {
        z = static_cast<float>(depth.at<double>(y, x));
    }
    else
    {
        return -1.0f;
    }

    return IsValidDepth(z) ? z : -1.0f;
}

bool DepthLayerReliability::IsInsideBox(const cv::Point2f& pt, const YoloBox& box)
{
    return pt.x >= box.x1 && pt.x <= box.x2 && pt.y >= box.y1 && pt.y <= box.y2;
}

cv::Rect DepthLayerReliability::ClampRect(const cv::Rect& rect, int cols, int rows)
{
    const int x1 = std::max(0, rect.x);
    const int y1 = std::max(0, rect.y);
    const int x2 = std::min(cols, rect.x + rect.width);
    const int y2 = std::min(rows, rect.y + rect.height);
    if(x2 <= x1 || y2 <= y1)
        return cv::Rect();
    return cv::Rect(x1, y1, x2 - x1, y2 - y1);
}

cv::Rect DepthLayerReliability::BoxToRect(const YoloBox& box)
{
    const int x1 = static_cast<int>(std::floor(std::min(box.x1, box.x2)));
    const int y1 = static_cast<int>(std::floor(std::min(box.y1, box.y2)));
    const int x2 = static_cast<int>(std::ceil(std::max(box.x1, box.x2)));
    const int y2 = static_cast<int>(std::ceil(std::max(box.y1, box.y2)));
    return cv::Rect(x1, y1, std::max(0, x2 - x1), std::max(0, y2 - y1));
}

float DepthLayerReliability::LabelWeight(FeatureReliabilityLabel label)
{
    switch(label)
    {
    case FeatureReliabilityLabel::STATIC_FEATURE:
        return EdgeDRConfig::WEIGHT_STATIC;
    case FeatureReliabilityLabel::DYNAMIC_FOREGROUND:
        return EdgeDRConfig::WEIGHT_DYNAMIC;
    case FeatureReliabilityLabel::UNCERTAIN_BOUNDARY:
        return EdgeDRConfig::WEIGHT_UNCERTAIN;
    case FeatureReliabilityLabel::INVALID_DEPTH_FEATURE:
        return EdgeDRConfig::WEIGHT_INVALID_DEPTH;
    case FeatureReliabilityLabel::OUTSIDE_BOX:
    default:
        return EdgeDRConfig::WEIGHT_OUTSIDE_BOX;
    }
}

void DepthLayerReliability::Compute(const cv::Mat& depth,
                                    const std::vector<cv::KeyPoint>& keypoints,
                                    const std::vector<YoloBox>& boxes,
                                    std::vector<float>& featureWeights,
                                    std::vector<unsigned char>& featureLabels) const
{
    const size_t nFeatures = keypoints.size();
    featureWeights.assign(nFeatures, EdgeDRConfig::WEIGHT_OUTSIDE_BOX);
    featureLabels.assign(nFeatures, static_cast<unsigned char>(FeatureReliabilityLabel::OUTSIDE_BOX));

    if(depth.empty() || boxes.empty() || keypoints.empty())
        return;

    cv::Mat depthMeters;
    const cv::Mat* pDepth = &depth;
    if(depth.type() != CV_32FC1)
    {
        if(depth.type() == CV_16UC1)
            depth.convertTo(depthMeters, CV_32F, 1.0 / std::max(1.0f, mDepthFactor));
        else if(depth.channels() == 1)
            depth.convertTo(depthMeters, CV_32F);
        else
            return;
        pDepth = &depthMeters;
    }

    const cv::Mat& depth32m = *pDepth;
    const int step = std::max(1, EdgeDRConfig::DEPTH_GRID_DOWNSAMPLE);

    for(const YoloBox& box : boxes)
    {
        cv::Rect boxRect = ClampRect(BoxToRect(box), depth32m.cols, depth32m.rows);
        if(boxRect.empty())
            continue;

        const int expandX = static_cast<int>(std::round(boxRect.width * EdgeDRConfig::ROI_EXPAND_RATIO));
        const int expandY = static_cast<int>(std::round(boxRect.height * EdgeDRConfig::ROI_EXPAND_RATIO));
        cv::Rect roi(boxRect.x - expandX,
                     boxRect.y - expandY,
                     boxRect.width + 2 * expandX,
                     boxRect.height + 2 * expandY);
        roi = ClampRect(roi, depth32m.cols, depth32m.rows);
        if(roi.empty())
            continue;

        const int gridCols = std::max(1, (roi.width + step - 1) / step);
        const int gridRows = std::max(1, (roi.height + step - 1) / step);
        const int gridSize = gridCols * gridRows;

        std::vector<float> gridDepth(gridSize, -1.0f);
        std::vector<unsigned char> backgroundConnected(gridSize, 0);

        for(int gy = 0; gy < gridRows; ++gy)
        {
            for(int gx = 0; gx < gridCols; ++gx)
            {
                const int px = std::min(roi.x + gx * step + step / 2, roi.x + roi.width - 1);
                const int py = std::min(roi.y + gy * step + step / 2, roi.y + roi.height - 1);
                gridDepth[gy * gridCols + gx] = GetDepthInMeters(depth32m, px, py);
            }
        }

        if(EdgeDRConfig::ENABLE_BACKGROUND_CONNECTIVITY)
        {
            std::queue<int> q;
            for(int gy = 0; gy < gridRows; ++gy)
            {
                for(int gx = 0; gx < gridCols; ++gx)
                {
                    const int px = std::min(roi.x + gx * step + step / 2, roi.x + roi.width - 1);
                    const int py = std::min(roi.y + gy * step + step / 2, roi.y + roi.height - 1);
                    if(boxRect.contains(cv::Point(px, py)))
                        continue;

                    const int id = gy * gridCols + gx;
                    if(gridDepth[id] > 0.0f && !backgroundConnected[id])
                    {
                        backgroundConnected[id] = 1;
                        q.push(id);
                    }
                }
            }

            const int dx[4] = {1, -1, 0, 0};
            const int dy[4] = {0, 0, 1, -1};
            while(!q.empty())
            {
                const int id = q.front();
                q.pop();
                const int gx = id % gridCols;
                const int gy = id / gridCols;

                for(int k = 0; k < 4; ++k)
                {
                    const int nx = gx + dx[k];
                    const int ny = gy + dy[k];
                    if(nx < 0 || ny < 0 || nx >= gridCols || ny >= gridRows)
                        continue;

                    const int nid = ny * gridCols + nx;
                    if(backgroundConnected[nid] || gridDepth[nid] <= 0.0f)
                        continue;

                    if(std::fabs(gridDepth[id] - gridDepth[nid]) <= EdgeDRConfig::DEPTH_CONN_THRESH_M)
                    {
                        backgroundConnected[nid] = 1;
                        q.push(nid);
                    }
                }
            }
        }

        const float boundaryMargin = std::max(2.0f, EdgeDRConfig::BOX_BOUNDARY_RATIO *
                                                    static_cast<float>(std::min(boxRect.width, boxRect.height)));

        for(size_t i = 0; i < nFeatures; ++i)
        {
            const cv::Point2f& pt = keypoints[i].pt;
            if(!IsInsideBox(pt, box))
                continue;

            FeatureReliabilityLabel label = FeatureReliabilityLabel::DYNAMIC_FOREGROUND;
            const int px = cvRound(pt.x);
            const int py = cvRound(pt.y);
            const float featureDepth = GetDepthInMeters(depth32m, px, py);

            if(featureDepth <= 0.0f)
            {
                label = EdgeDRConfig::ENABLE_INVALID_DEPTH_SOFT_WEIGHT ?
                        FeatureReliabilityLabel::INVALID_DEPTH_FEATURE :
                        FeatureReliabilityLabel::DYNAMIC_FOREGROUND;
            }
            else
            {
                const bool nearBoundary =
                    (pt.x - box.x1) < boundaryMargin || (box.x2 - pt.x) < boundaryMargin ||
                    (pt.y - box.y1) < boundaryMargin || (box.y2 - pt.y) < boundaryMargin;

                const int gx = std::max(0, std::min(gridCols - 1, (px - roi.x) / step));
                const int gy = std::max(0, std::min(gridRows - 1, (py - roi.y) / step));
                const int gid = gy * gridCols + gx;

                bool depthDiscontinuity = false;
                const int dx[4] = {1, -1, 0, 0};
                const int dy[4] = {0, 0, 1, -1};
                for(int k = 0; k < 4; ++k)
                {
                    const int nx = gx + dx[k];
                    const int ny = gy + dy[k];
                    if(nx < 0 || ny < 0 || nx >= gridCols || ny >= gridRows)
                        continue;
                    const float nd = gridDepth[ny * gridCols + nx];
                    if(nd > 0.0f && std::fabs(featureDepth - nd) > EdgeDRConfig::DEPTH_DISCONTINUITY_THRESH_M)
                    {
                        depthDiscontinuity = true;
                        break;
                    }
                }

                if(EdgeDRConfig::ENABLE_BOUNDARY_SOFT_WEIGHT && (nearBoundary || depthDiscontinuity))
                    label = FeatureReliabilityLabel::UNCERTAIN_BOUNDARY;
                else if(!EdgeDRConfig::ENABLE_BACKGROUND_CONNECTIVITY)
                    label = FeatureReliabilityLabel::UNCERTAIN_BOUNDARY;
                else if(gid >= 0 && gid < gridSize && backgroundConnected[gid])
                    label = FeatureReliabilityLabel::STATIC_FEATURE;
                else
                    label = FeatureReliabilityLabel::DYNAMIC_FOREGROUND;
            }

            const float weight = LabelWeight(label);
            if(weight < featureWeights[i] ||
               featureLabels[i] == static_cast<unsigned char>(FeatureReliabilityLabel::OUTSIDE_BOX))
            {
                featureWeights[i] = weight;
                featureLabels[i] = static_cast<unsigned char>(label);
            }
        }
    }
}

} // namespace ORB_SLAM3
