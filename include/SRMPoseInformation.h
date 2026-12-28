#ifndef SRM_POSE_INFORMATION_H
#define SRM_POSE_INFORMATION_H
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
namespace SRMExperiment {
typedef Eigen::Matrix<double,6,6> PoseInformation;
// Left camera-frame perturbation [translation,rotation]. Used only for local
// support and influence budgeting, not a replacement for g2o's Jacobians.
inline PoseInformation ProjectionInformation(const Eigen::Vector3d& p,
        double fx, double fy, double bf, double precision, bool stereo) {
    PoseInformation H = PoseInformation::Zero();
    if(!p.allFinite() || p.z() <= 0 || !std::isfinite(precision) || precision <= 0) return H;
    const double x=p.x(),y=p.y(),z=p.z(),iz=1.0/z;
    Eigen::Matrix<double,3,3> P = Eigen::Matrix3d::Zero();
    P(0,0)=fx*iz; P(0,2)=-fx*x*iz*iz;
    P(1,1)=fy*iz; P(1,2)=-fy*y*iz*iz;
    if(stereo) { P.row(2)=P.row(0); P(2,2)+=bf*iz*iz; }
    Eigen::Matrix<double,3,6> motion;
    motion.leftCols<3>() = Eigen::Matrix3d::Identity();
    motion.rightCols<3>() << 0,z,-y, -z,0,x, y,-x,0;
    const Eigen::Matrix<double,3,6> J = P*motion;
    H.noalias() = precision*J.transpose()*J;
    return H;
}
inline bool SupportedInformation(const PoseInformation& H) {
    if(!H.allFinite()) return false;
    Eigen::Matrix<double,6,1> d;
    for(int k=0;k<6;++k) {
        if(H(k,k) <= 1e-9) return false;
        d[k]=1.0/std::sqrt(H(k,k));
    }
    // Diagonal normalization removes translation/rotation unit scaling.
    const PoseInformation normalized=d.asDiagonal()*H*d.asDiagonal();
    Eigen::SelfAdjointEigenSolver<PoseInformation> eig(normalized,Eigen::EigenvaluesOnly);
    return eig.info()==Eigen::Success && eig.eigenvalues().allFinite() &&
           eig.eigenvalues()[0] > 1e-5*eig.eigenvalues()[5];
}
inline double ForegroundInformationScale(const PoseInformation& background,
                                          const PoseInformation& foreground) {
    if(!SupportedInformation(background) || !foreground.allFinite()) return 0.0;
    Eigen::GeneralizedSelfAdjointEigenSolver<PoseInformation> eig(
        foreground,background,Eigen::EigenvaluesOnly);
    if(eig.info()!=Eigen::Success || !eig.eigenvalues().allFinite()) return 0.0;
    const double largest=eig.eigenvalues()[5];
    // At this linearization, foreground information <= .25 background in ALL
    // directions. Not an observability, nonlinear stability or no-drift proof.
    return largest > 0.25 ? 0.25/largest : 1.0;
}
}
#endif
