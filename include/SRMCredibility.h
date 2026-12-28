#ifndef SRM_CREDIBILITY_H
#define SRM_CREDIBILITY_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace SRMExperiment {
// z means consistency with THIS landmark's current world position, not class.
// A finite semantic likelihood ratio permits geometric recovery of an object
// still labelled person/monitor. These are model assumptions, not calibrated
// class probabilities. Keep measurement evidence separate from influence caps.
inline float StaticPrior(float risk, float history) {
    if(!std::isfinite(risk)) risk = 1.0f;
    if(!std::isfinite(history)) history = 0.5f;
    risk = std::max(0.0f, std::min(1.0f, risk));
    history = std::max(0.1f, std::min(0.95f, history));
    const double odds = (history / (1.0-history)) * std::exp(-3.0*risk);
    return static_cast<float>(std::max(0.02, std::min(0.98, odds/(1.0+odds))));
}
inline float StaticPosterior(float prior, double rawChi2, int dimensions) {
    if(!std::isfinite(prior) || !std::isfinite(rawChi2) || rawChi2 < 0 ||
       (dimensions != 2 && dimensions != 3))
        return 0.001f;
    prior = std::max(0.001f, std::min(0.999f, prior));
    // Static N(0,I) versus broad N(0,25 I), evaluated on UNWEIGHTED residuals.
    const double logOdds = std::log(prior/(1.0-prior)) +
        0.5*dimensions*std::log(25.0) - 0.5*rawChi2*(1.0-1.0/25.0);
    const double q = 1.0/(1.0+std::exp(std::max(-40.0,std::min(40.0,-logOdds))));
    return static_cast<float>(std::max(0.001,std::min(0.999,q)));
}
// A fitted residual may reduce a risky constraint, but cannot by itself
// promote its influence above the semantic/history prior. Evidence and the
// optimizer's information weight are distinct quantities. No zero class mask.
inline float ResidualInfluenceWeight(float prior, float evidence, bool highRisk) {
    if(!std::isfinite(prior) || !std::isfinite(evidence)) return 0.001f;
    prior=std::max(0.001f,std::min(0.999f,prior));
    evidence=std::max(0.001f,std::min(0.999f,evidence));
    return highRisk ? std::min(prior,evidence) : evidence;
}
inline bool RecoveryDepthConsistent(double measured, double predicted) {
    return std::isfinite(measured) && std::isfinite(predicted) && measured > 0 && predicted > 0 &&
           std::abs(measured-predicted) <= std::max(0.04, 0.02*measured);
}
// Deterministic landmark-level split is stable across repeated pose calls in
// the same frame. It is a holdout, NOT statistical independence across SLAM.
inline bool ValidationLandmark(std::uint64_t id) {
    id ^= id >> 33; id *= UINT64_C(0xff51afd7ed558ccd); id ^= id >> 33;
    return (id & 3u) == 0;
}
struct TemporalCredibility {
    float mean = 0.5f;
    unsigned count = 0;
    std::uint64_t lastFrame = std::numeric_limits<std::uint64_t>::max();
    bool Observe(std::uint64_t frame, float evidence) {
        if(!std::isfinite(evidence) || (count && frame <= lastFrame)) return false;
        lastFrame = frame;
        const float gain = 1.0f / static_cast<float>(std::min(8u,count+1));
        mean += gain*(std::max(0.0f,std::min(1.0f,evidence))-mean);
        count = std::min(32u,count+1);
        return true;
    }
    float Combine(float semanticHistory) const {
        const float strength = 0.8f*std::min(1.0f,count/6.0f);
        return (1.0f-strength)*semanticHistory + strength*mean;
    }
};
} // namespace SRMExperiment
#endif
