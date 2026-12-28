#ifndef SRM_GUARD_MEMO_H
#define SRM_GUARD_MEMO_H

#include <array>
#include <cstdint>

namespace SRMExperiment {
// Call-local epochs. Information changes invalidate chi2 checks, but cannot
// change camera coordinates or depth checks. Every solve/reset invalidates both.
class GuardEpochs {
    std::uint64_t pose_ = 1, geometry_ = 1;
public:
    std::uint64_t Pose() const { return pose_; }
    std::uint64_t Geometry() const { return geometry_; }
    void PoseChanged() { ++pose_; ++geometry_; }
    void Reweighted() { ++geometry_; }
};
// Never share across frames, pose calls, map updates or threads. Position/Depth
// use GuardEpochs::Pose(); Geometry uses GuardEpochs::Geometry(). Zero is empty.
class GuardMemo {
    std::uint64_t positionEpoch_ = 0, geometryEpoch_ = 0, depthEpoch_ = 0;
    std::array<double, 3> position_{{0.0, 0.0, 0.0}};
    bool geometry_ = false, depth_ = false;
public:
    template<class Compute>
    const std::array<double, 3>& Position(std::uint64_t epoch, Compute compute) {
        if(positionEpoch_ != epoch) {
            position_ = compute();
            positionEpoch_ = epoch;
        }
        return position_;
    }
    template<class Compute>
    bool Geometry(std::uint64_t epoch, Compute compute) {
        if(geometryEpoch_ != epoch) {
            geometry_ = compute();
            geometryEpoch_ = epoch;
        }
        return geometry_;
    }
    template<class Compute>
    bool Depth(std::uint64_t epoch, Compute compute) {
        if(depthEpoch_ != epoch) {
            depth_ = compute();
            depthEpoch_ = epoch;
        }
        return depth_;
    }
};
}
#endif
