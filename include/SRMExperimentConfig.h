#ifndef SRM_EXPERIMENT_CONFIG_H
#define SRM_EXPERIMENT_CONFIG_H
// Generated preset: copy src and include together, then rebuild all affected objects.
namespace SRMExperiment {
constexpr const char* kVariant = "full";
constexpr const char* kRevision = "tracking_cap_full_20261009";
// Small per-instance closing repairs pinholes without Amos's 31x31 kernel.
constexpr int kSemanticCloseRadius = 1; // 3x3 ellipse; 0 disables closing
// Upper bound on the original-image boundary uncertainty at coarse octaves.
constexpr int kSemanticMaxBoundaryRadius = 6;
// Support heuristics for a background-only geometric reference, not a proof
// of observability. No sequence-name-dependent parameters are used.
constexpr int kBackgroundMinInliers = 40;
constexpr int kBackgroundMinCells = 6; // out of a 4 x 4 image grid
constexpr float kBackgroundMinInlierRatio = 0.60f;
constexpr int kBackgroundRansacIterations = 200;
constexpr float kBackgroundRansacPixels = 3.0f;
constexpr double kBackgroundRansacConfidence = 0.99;
// Post-fit checks use the SAME frozen background inliers for both poses.
constexpr double kBackgroundRetainedFraction = 0.90;
constexpr double kBackgroundCostRatio = 1.25;
constexpr double kBackgroundCostSlack = 0.02; // mean truncated normalized chi2
constexpr float kDepthConsistencyFloor = 0.30f; // metres
constexpr float kDepthConsistencyRelative = 0.03f;
// Image-space uncertainty band, in original camera pixels. The detected
// instance itself keeps risk 1; only the external band has fractional risk.
constexpr int kSemanticBoundaryRadius = 2;
constexpr float kSemanticBoundaryRisk = 0.75f;
static_assert(kSemanticBoundaryRadius >= 0, "Boundary radius must be nonnegative");
static_assert(kSemanticCloseRadius >= 0, "Closing radius must be nonnegative");
static_assert(kSemanticMaxBoundaryRadius >= kSemanticBoundaryRadius,
              "Maximum boundary radius must include the base band");
static_assert(kSemanticBoundaryRisk >= 0.5f && kSemanticBoundaryRisk <= 1.0f,
              "Boundary observations must remain high risk");
// Additional RGB-D startup gate after semantic admission and valid-depth
// checks. These are support heuristics, not an observability guarantee.
constexpr int kInitMinLowRiskDepthPoints = 80;
constexpr int kInitGridRows = 4;
constexpr int kInitGridCols = 4;
constexpr int kInitMinOccupiedCells = 6;
static_assert(kInitMinLowRiskDepthPoints > 0, "Startup requires map support");
static_assert(kInitGridRows > 0 && kInitGridCols > 0, "Invalid startup grid");
static_assert(kInitMinOccupiedCells > 0 &&
              kInitMinOccupiedCells <= kInitGridRows * kInitGridCols,
              "Invalid startup coverage requirement");
constexpr bool kRiskWeighting = true;
constexpr int kGtMode = 3;
constexpr bool kBARisk = true;
constexpr bool kAdmission = true;
constexpr bool kTemporalReliability = true;
constexpr bool kLifecycle = true;
constexpr bool kRawGeometry = true;
constexpr bool kSemanticFrontend = true;
constexpr float kFixedHighRiskWeight = 0.10f;
static_assert(!kLifecycle || kTemporalReliability, "Lifecycle requires temporal reliability");
}
#endif
