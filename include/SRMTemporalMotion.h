#ifndef SRM_TEMPORAL_MOTION_H
#define SRM_TEMPORAL_MOTION_H
#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <vector>

namespace SRMExperiment {
// An observation-pair test, not a second pose estimator. RGB-D reprojection
// remains defined under pure rotation, unlike a fundamental matrix from tiny t.
struct TemporalResidual {
    bool available = false;
    bool hasDepth = false;
    double imageChi2 = 0.0;
    double depthChi2 = 0.0;
};
inline double TemporalDepthSigma(double z) {
    // Conservative heuristic noise scale in METRES; not sensor calibration.
    return 0.01 + 0.01*std::max(0.0,z);
}
inline TemporalResidual RGBDTemporalResidual(
        const Eigen::Matrix3d& rotation, const Eigen::Vector3d& translation,
        double previousU, double previousV, double previousDepth,
        double previousFx, double previousFy, double previousCx, double previousCy,
        double currentU, double currentV, double currentDepth,
        double currentFx, double currentFy, double currentCx, double currentCy,
        double previousPixelVariance, double currentPixelVariance) {
    TemporalResidual result;
    if(!rotation.allFinite() || !translation.allFinite() ||
       !std::isfinite(previousU) || !std::isfinite(previousV) ||
       !std::isfinite(currentU) || !std::isfinite(currentV) ||
       !std::isfinite(previousDepth) || previousDepth<=0 ||
       !std::isfinite(previousFx) || !std::isfinite(previousFy) ||
       !std::isfinite(currentFx) || !std::isfinite(currentFy) ||
       previousFx<=0 || previousFy<=0 || currentFx<=0 || currentFy<=0 ||
       !std::isfinite(previousPixelVariance) || previousPixelVariance<=0 ||
       !std::isfinite(currentPixelVariance) || currentPixelVariance<=0) return result;
    const Eigen::Vector3d ray((previousU-previousCx)/previousFx,
                             (previousV-previousCy)/previousFy,1.0);
    const Eigen::Vector3d rotatedRay=rotation*ray;
    const Eigen::Vector3d point=rotatedRay*previousDepth+translation;
    if(!point.allFinite() || point.z()<=0.05) return result;
    const double iz=1.0/point.z();
    Eigen::Matrix<double,2,3> projection;
    projection << currentFx*iz,0,-currentFx*point.x()*iz*iz,
                  0,currentFy*iz,-currentFy*point.y()*iz*iz;
    Eigen::Matrix<double,3,2> previousPixelJacobian;
    previousPixelJacobian.col(0)=rotation.col(0)*(previousDepth/previousFx);
    previousPixelJacobian.col(1)=rotation.col(1)*(previousDepth/previousFy);
    const Eigen::Matrix2d pixelJacobian=projection*previousPixelJacobian;
    const Eigen::Vector2d depthJacobian=projection*rotatedRay;
    const double sigmaZ=TemporalDepthSigma(previousDepth);
    const Eigen::Matrix2d covariance=Eigen::Matrix2d::Identity()*currentPixelVariance +
        previousPixelVariance*pixelJacobian*pixelJacobian.transpose() +
        sigmaZ*sigmaZ*depthJacobian*depthJacobian.transpose();
    if(!covariance.allFinite()) return result;
    Eigen::LDLT<Eigen::Matrix2d> solve(covariance);
    if(solve.info()!=Eigen::Success || !solve.isPositive()) return result;
    const Eigen::Vector2d error(currentU-(currentFx*point.x()*iz+currentCx),
                               currentV-(currentFy*point.y()*iz+currentCy));
    const double chi2=error.dot(solve.solve(error));
    if(!std::isfinite(chi2) || chi2<0) return result;
    result.available=true;
    result.imageChi2=chi2;
    if(std::isfinite(currentDepth) && currentDepth>0) {
        const double sigmaCurrent=TemporalDepthSigma(currentDepth);
        const double variance=sigmaCurrent*sigmaCurrent +
            sigmaZ*sigmaZ*rotatedRay.z()*rotatedRay.z() +
            previousPixelVariance*previousPixelJacobian.row(2).squaredNorm();
        result.depthChi2=(currentDepth-point.z())*(currentDepth-point.z())/variance;
        result.hasDepth=std::isfinite(result.depthChi2);
    }
    return result;
}
inline double TemporalNoiseScale(std::vector<double> samples, double referenceMedian) {
    // Held-out low-risk pairs calibrate unmodelled pose and association noise.
    // Never shrink the nominal covariance; no ground truth enters this test.
    if(samples.size()<8 || !(referenceMedian>0)) return 1.0;
    for(double x:samples) if(!std::isfinite(x) || x<0) return 1.0;
    const auto middle=samples.begin()+samples.size()/2;
    std::nth_element(samples.begin(),middle,samples.end());
    return std::max(1.0,*middle/referenceMedian);
}
inline bool TemporalMotionRejected(const TemporalResidual& residual,
                                   double imageScale, double depthScale) {
    if(!residual.available) return false; // No evidence is not evidence of motion.
    return residual.imageChi2/std::max(1.0,imageScale)>9.210340372 ||
        (residual.hasDepth && residual.depthChi2/std::max(1.0,depthScale)>10.82756617);
}
} // namespace SRMExperiment
#endif
