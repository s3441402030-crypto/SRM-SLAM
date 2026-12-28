#ifndef SRM_EXPERIMENT_SUPPORT_H
#define SRM_EXPERIMENT_SUPPORT_H

#include "SRMExperimentConfig.h"
#include "SRMCredibility.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <string>
#include <utility>

namespace SRMExperiment {
inline int SemanticBoundaryRadius(float octaveScale) {
    if(!std::isfinite(octaveScale) || octaveScale <= 1.0f)
        return kSemanticBoundaryRadius;
    return static_cast<int>(std::ceil(std::min(float(kSemanticMaxBoundaryRadius),
        kSemanticBoundaryRadius * octaveScale)));
}
// Eight bounded probes of an already-expanded mask. This approximates the
// coarse-octave uncertainty band; it is not a full ORB descriptor-footprint test.
inline bool TouchesSemanticBoundary(const unsigned char* mask, int rows, int cols,
                                   std::size_t stride, int x, int y, int radius) {
    if(!mask || rows <= 0 || cols <= 0 || x < 0 || x >= cols || y < 0 || y >= rows)
        return false;
    if(mask[std::size_t(y) * stride + x]) return true;
    const int extra = std::min(kSemanticMaxBoundaryRadius, radius) - kSemanticBoundaryRadius;
    if(extra <= 0) return false;
    for(int dy = -1; dy <= 1; ++dy) {
        const int py = y + dy * extra;
        if(py < 0 || py >= rows) continue;
        const unsigned char* row = mask + std::size_t(py) * stride;
        for(int dx = -1; dx <= 1; ++dx) {
            if(dx == 0 && dy == 0) continue;
            const int px = x + dx * extra;
            if(px >= 0 && px < cols && row[px]) return true;
        }
    }
    return false;
}
inline float Clamp(float value) { return std::max(0.0f, std::min(1.0f, value)); }
inline float Availability(float quantity, float coverage) {
    switch (kGtMode) {
    case 1: return Clamp(quantity);
    case 2: return Clamp(0.50f + 0.50f * coverage);
    case 3: return Clamp(quantity * (0.50f + 0.50f * coverage));
    default: return 0.0f;
    }
}
inline float HighRiskWeight(float score) {
    // Retain a usable fallback contribution even when reliable constraints are
    // abundant.  The previous [0.01, 0.20] range could almost switch off every
    // observation affected by a slightly oversized semantic mask.
    return kGtMode == 0 ? kFixedHighRiskWeight : 0.05f + 0.25f * (1.0f - Clamp(score));
}
inline float ReliabilityWeight(float reliability) {
    return kTemporalReliability ? 0.50f + 0.50f * Clamp(reliability) : 1.0f;
}
inline float TrackingWeight(float risk, float score, float reliability) {
    if (!kRiskWeighting) return 1.0f;
    // The credibility prior is the primary per-observation weight.  Current
    // low-risk support also supplies an upper bound on semantic high-risk
    // influence.  This restores the useful v7 behaviour when the stricter v8
    // background reference cannot be authorized (common under strong rotation
    // and little translation), while retaining the finite probabilistic prior.
    const float credibility = StaticPrior(risk,reliability);
    const float supportCap = 1.0f - Clamp(risk) *
        (1.0f - HighRiskWeight(score));
    return std::max(0.001f, std::min(credibility,supportCap));
}
inline float BAWeight(float risk, float reliability) {
    if (!kRiskWeighting || !kBARisk) return 1.0f;
    return StaticPrior(risk,reliability);
}
inline float GeometryChi2(float weighted, float weight) {
    return kRawGeometry ? weighted / std::max(weight, 1e-3f) : weighted;
}

// Fixed full-build policy; no environment feature switch.
inline bool BackgroundGuardEnabled() {
    return true; // Full v8 has no runtime feature switches.
}

inline bool BackgroundJointAcceptable(size_t anchors, double seedCost,
                                      int inliers, int cells, double cost, bool finitePose) {
    if(!finitePose || !std::isfinite(seedCost) || !std::isfinite(cost) ||
       seedCost < 0.0 || cost < 0.0 || anchors < size_t(kBackgroundMinInliers)) return false;
    return inliers >= kBackgroundMinInliers && cells >= kBackgroundMinCells &&
           inliers >= kBackgroundRetainedFraction * anchors &&
           cost <= std::max(kBackgroundCostRatio * seedCost, seedCost + kBackgroundCostSlack);
}

struct PoseSupportDecision {
    bool track;
    bool map;
};
inline PoseSupportDecision DecidePoseSupport(bool finitePose, int lowRiskInliers,
        int occupiedCells, double lowRiskWeightSum, bool referenceChecked,
        bool referenceRetained, bool independentValidated) {
    // Weaker than full-reference authorization: continue tracking without
    // requiring every frame to produce a 40-point PnP/holdout reference.
    // Count only final, depth-consistent, nonsuppressed low-risk inliers.
    const bool supported = finitePose && lowRiskInliers >= 12 && occupiedCells >= 4 &&
        std::isfinite(lowRiskWeightSum) && lowRiskWeightSum >= 6.0;
    // A reference frozen at a predicted pose is not a tracking measurement.
    // Its failed retention can deny mapping, but must not veto otherwise
    // supported final tracking and force relocalization on that basis alone.
    const bool track = supported;
    return {track, track && (independentValidated ||
        (referenceChecked && referenceRetained))};
}
inline bool TrajectoryTimeValid(double timestamp, double previous) {
    return std::isfinite(timestamp) && timestamp > previous;
}
inline bool FramePoseRecordLost(bool hasPose, bool trackingOK, bool qualityChecked,
                                bool trackingSupported) {
    return !hasPose || !trackingOK || (qualityChecked && !trackingSupported);
}

// Source-compatible quiet adapters for inherited call sites. No CSV writer,
// environment switch, clock, mutex, counter or stored callback remains here.
constexpr bool LoggingEnabled() { return false; }
constexpr bool DetailedLogging() { return false; }
inline void Record(const char*, std::uint64_t, std::uint64_t,
                   std::initializer_list<double>) {}
class Timer {
public:
    explicit Timer(const char*, std::uint64_t = 0) {}
    constexpr double Milliseconds() const { return 0.0; }
};
class ExitRecord {
public:
    template<class Callback>
    explicit ExitRecord(Callback&&) {}
};
} // namespace SRMExperiment
#endif
