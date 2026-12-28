#ifndef SRM_POSE_AUDIT_H
#define SRM_POSE_AUDIT_H
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <string>
#include <vector>

namespace SRMExperiment {
// All recorded poses are Tcw: tx ty tz qx qy qz qw. Plain arrays avoid aligned
// Eigen allocation in the buffer. No timers, console or disk I/O in Record().
typedef std::array<double,7> AuditPoseValues;
template<class Quaternion, class Translation>
inline AuditPoseValues AuditPose(const Quaternion& q, const Translation& t) {
    return {{double(t[0]),double(t[1]),double(t[2]),double(q.x()),
             double(q.y()),double(q.z()),double(q.w())}};
}
struct PoseAuditRow {
    std::uint64_t order = 0, frame = 0;
    double time = 0;
    std::array<int,10> flags{};
    std::array<int,7> counts{};
    std::array<double,6> costs{};
    std::array<AuditPoseValues,4> poses{};
};
struct BAAuditRow {
    std::uint64_t order = 0, map = 0, trigger = 0, keyframe = 0;
    double time = 0;
    AuditPoseValues before{}, after{};
};
struct FrameAuditRow {
    std::uint64_t order = 0, map = 0, frame = 0;
    double time = 0;
    // state, has_pose, quality_checked, tracking_supported, map_allowed
    std::array<int,5> flags{};
    AuditPoseValues pose{};
};
class PoseAudit {
public:
    static PoseAudit& Instance() { static PoseAudit audit; return audit; }
    void Record(PoseAuditRow row) {
        std::lock_guard<std::mutex> lock(mutex_);
        row.order = ++order_;
        if(poses_.size() < limit_) poses_.push_back(row); else ++droppedPoses_;
    }
    void Record(BAAuditRow row) {
        std::lock_guard<std::mutex> lock(mutex_);
        row.order = ++order_;
        if(ba_.size() < limit_) ba_.push_back(row); else ++droppedBA_;
    }
    void Record(FrameAuditRow row) {
        std::lock_guard<std::mutex> lock(mutex_);
        row.order = ++order_;
        if(frames_.size() < limit_) frames_.push_back(row); else ++droppedFrames_;
    }
    // Called only after System::Shutdown joins the tracking/mapping workers.
    // Event order is append order, not a precise solver start/end timestamp.
    bool Write(const std::string& directory) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::ofstream p(directory+"SRMPoseAudit.txt"), b(directory+"SRMBAAudit.txt"),
                      f(directory+"SRMFrameAudit.txt");
        if(!p || !b || !f) return false;
        p << std::setprecision(17);
        b << std::setprecision(17);
        f << std::setprecision(17);
        p << "# Tcw poses; columns: order frame timestamp bg_accepted independent "
             "fallback_reference bg_rollback joint_retained rescued rescue_failed invalid "
             "tracking_supported map_allowed bg_candidates bg_inliers bg_cells fallback_anchors "
             "joint_fallback_inliers final_fallback_inliers final_total_inliers bg_seed_cost "
             "joint_bg_cost validation_seed_cost fallback_seed_cost joint_fallback_cost "
             "final_fallback_cost input_txyz_qxyzw reference_txyz_qxyzw joint_txyz_qxyzw selected_txyz_qxyzw\n";
        p << "# dropped_records " << droppedPoses_ << '\n';
        for(const auto& row : poses_) {
            p << row.order << ' ' << row.frame << ' ' << row.time;
            Values(p,row.flags); Values(p,row.counts); Values(p,row.costs);
            for(const auto& pose : row.poses) Values(p,pose);
            p << '\n';
        }
        b << "# local_visual_BA only; Tcw; columns: order map trigger_keyframe keyframe "
             "timestamp before_txyz_qxyzw after_txyz_qxyzw\n";
        b << "# dropped_records " << droppedBA_ << '\n';
        for(const auto& row : ba_) {
            b << row.order << ' ' << row.map << ' ' << row.trigger << ' '
              << row.keyframe << ' ' << row.time;
            Values(b,row.before); Values(b,row.after); b << '\n';
        }
        f << "# online_Tcw, not final BA-corrected trajectory; columns: order map frame "
             "timestamp state has_pose quality_checked tracking_supported map_allowed txyz_qxyzw\n";
        f << "# dropped_records " << droppedFrames_ << '\n';
        for(const auto& row : frames_) {
            f << row.order << ' ' << row.map << ' ' << row.frame << ' ' << row.time;
            Values(f,row.flags); Values(f,row.pose); f << '\n';
        }
        p.close(); b.close(); f.close();
        return bool(p) && bool(b) && bool(f);
    }
private:
    PoseAudit() { poses_.reserve(4096); ba_.reserve(4096); frames_.reserve(4096); }
    template<class T, std::size_t N>
    static void Values(std::ostream& stream, const std::array<T,N>& values) {
        for(const auto& value : values) stream << ' ' << value;
    }
    // Keep the first 100k of each type. Report overflow; never silently
    // interpret a truncated trace as a complete sequence.
    static constexpr std::size_t limit_ = 100000;
    std::mutex mutex_;
    std::uint64_t order_ = 0, droppedPoses_ = 0, droppedBA_ = 0, droppedFrames_ = 0;
    std::vector<PoseAuditRow> poses_;
    std::vector<BAAuditRow> ba_;
    std::vector<FrameAuditRow> frames_;
};
} // namespace SRMExperiment
#endif
