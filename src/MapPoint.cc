#include "SRMExperimentSupport.h"
/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
* the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/

#include "MapPoint.h"
#include "ORBmatcher.h"

#include<mutex>
#include <algorithm>
#include <cmath>

namespace ORB_SLAM3
{

long unsigned int MapPoint::nNextId=0;
mutex MapPoint::mGlobalMutex;

namespace
{
// YZ-U-SLAM MapPoint lifecycle parameters.
// Reliability is recomputed from the currently valid observation set using a
// temporally decayed static-evidence model rather than irreversible score steps.
const float YZ_MP_INITIAL_RELIABILITY = 0.80f;
const float YZ_MP_HISTORY_DECAY = 0.98f;
const float YZ_MP_QUARANTINE_THRESHOLD = 0.35f;
// Require a longer temporal history before removing a point from ordinary
// optimization.  This reduces false quarantine caused by short mask flicker.
const int   YZ_MP_MIN_HIGH_RISK_OBS_TO_QUARANTINE = 5;
const int   YZ_MP_RECOVERY_VALIDATIONS_REQUIRED = 3;
const int   YZ_MP_RETIRE_VALIDATION_ATTEMPTS = 12;
const int   YZ_MP_MAX_RECOVERY_EVIDENCE_CREDITS = 6;
const float YZ_MP_RECOVERY_RELIABILITY_FLOOR = 0.65f;
const float YZ_MP_FALLBACK_EMA_MEMORY = 0.90f;

inline float YZClampReliability(const float v)
{
    if(v < 0.0f) return 0.0f;
    if(v > 1.0f) return 1.0f;
    return v;
}
}

MapPoint::MapPoint():
    mnFirstKFid(0), mnFirstFrame(0), nObs(0), mnTrackReferenceForFrame(0),
    mnLastFrameSeen(0), mnBALocalForKF(0), mnFuseCandidateForKF(0), mnLoopPointForKF(0), mnCorrectedByKF(0),
    mnCorrectedReference(0), mnBAGlobalForKF(0), mnVisible(1), mnFound(1), mbBad(false),
    mpReplaced(static_cast<MapPoint*>(NULL)),
    mfStaticReliability(YZ_MP_INITIAL_RELIABILITY), mnLowRiskObs(0), mnHighRiskObs(0),
    mbDynamicSuspended(false), mnQuarantineValidationSuccesses(0),
    mnQuarantineValidationAttempts(0), mnRecoveryEvidenceCredits(0),
    mbReliabilityRetireRequested(false)
{
    mpReplaced = static_cast<MapPoint*>(NULL);
}

MapPoint::MapPoint(const Eigen::Vector3f &Pos, KeyFrame *pRefKF, Map* pMap):
    mnFirstKFid(pRefKF->mnId), mnFirstFrame(pRefKF->mnFrameId), nObs(0), mnTrackReferenceForFrame(0),
    mnLastFrameSeen(0), mnBALocalForKF(0), mnFuseCandidateForKF(0), mnLoopPointForKF(0), mnCorrectedByKF(0),
    mnCorrectedReference(0), mnBAGlobalForKF(0), mpRefKF(pRefKF), mnVisible(1), mnFound(1), mbBad(false),
    mpReplaced(static_cast<MapPoint*>(NULL)), mfMinDistance(0), mfMaxDistance(0),
    mfStaticReliability(YZ_MP_INITIAL_RELIABILITY), mnLowRiskObs(0), mnHighRiskObs(0),
    mbDynamicSuspended(false), mnQuarantineValidationSuccesses(0),
    mnQuarantineValidationAttempts(0), mnRecoveryEvidenceCredits(0),
    mbReliabilityRetireRequested(false),
    mpMap(pMap), mnOriginMapId(pMap->GetId())
{
    SetWorldPos(Pos);

    mNormalVector.setZero();

    mbTrackInViewR = false;
    mbTrackInView = false;

    // MapPoints can be created from Tracking and Local Mapping. This mutex avoid conflicts with id.
    unique_lock<mutex> lock(mpMap->mMutexPointCreation);
    mnId=nNextId++;
}

MapPoint::MapPoint(const double invDepth, cv::Point2f uv_init, KeyFrame* pRefKF, KeyFrame* pHostKF, Map* pMap):
    mnFirstKFid(pRefKF->mnId), mnFirstFrame(pRefKF->mnFrameId), nObs(0), mnTrackReferenceForFrame(0),
    mnLastFrameSeen(0), mnBALocalForKF(0), mnFuseCandidateForKF(0), mnLoopPointForKF(0), mnCorrectedByKF(0),
    mnCorrectedReference(0), mnBAGlobalForKF(0), mpRefKF(pRefKF), mnVisible(1), mnFound(1), mbBad(false),
    mpReplaced(static_cast<MapPoint*>(NULL)), mfMinDistance(0), mfMaxDistance(0),
    mfStaticReliability(YZ_MP_INITIAL_RELIABILITY), mnLowRiskObs(0), mnHighRiskObs(0),
    mbDynamicSuspended(false), mnQuarantineValidationSuccesses(0),
    mnQuarantineValidationAttempts(0), mnRecoveryEvidenceCredits(0),
    mbReliabilityRetireRequested(false),
    mpMap(pMap), mnOriginMapId(pMap->GetId())
{
    mInvDepth=invDepth;
    mInitU=(double)uv_init.x;
    mInitV=(double)uv_init.y;
    mpHostKF = pHostKF;

    mNormalVector.setZero();

    // Worldpos is not set
    // MapPoints can be created from Tracking and Local Mapping. This mutex avoid conflicts with id.
    unique_lock<mutex> lock(mpMap->mMutexPointCreation);
    mnId=nNextId++;
}

MapPoint::MapPoint(const Eigen::Vector3f &Pos, Map* pMap, Frame* pFrame, const int &idxF):
    mnFirstKFid(-1), mnFirstFrame(pFrame->mnId), nObs(0), mnTrackReferenceForFrame(0), mnLastFrameSeen(0),
    mnBALocalForKF(0), mnFuseCandidateForKF(0),mnLoopPointForKF(0), mnCorrectedByKF(0),
    mnCorrectedReference(0), mnBAGlobalForKF(0), mpRefKF(static_cast<KeyFrame*>(NULL)), mnVisible(1),
    mnFound(1), mbBad(false), mpReplaced(NULL),
    mfStaticReliability(YZ_MP_INITIAL_RELIABILITY), mnLowRiskObs(0), mnHighRiskObs(0),
    mbDynamicSuspended(false), mnQuarantineValidationSuccesses(0),
    mnQuarantineValidationAttempts(0), mnRecoveryEvidenceCredits(0),
    mbReliabilityRetireRequested(false),
    mpMap(pMap), mnOriginMapId(pMap->GetId())
{
    SetWorldPos(Pos);

    Eigen::Vector3f Ow;
    if(pFrame -> Nleft == -1 || idxF < pFrame -> Nleft){
        Ow = pFrame->GetCameraCenter();
    }
    else{
        Eigen::Matrix3f Rwl = pFrame->GetRwc();
        Eigen::Vector3f tlr = pFrame->GetRelativePoseTlr().translation();
        Eigen::Vector3f twl = pFrame->GetOw();

        Ow = Rwl * tlr + twl;
    }
    mNormalVector = mWorldPos - Ow;
    mNormalVector = mNormalVector / mNormalVector.norm();

    Eigen::Vector3f PC = mWorldPos - Ow;
    const float dist = PC.norm();
    const int level = (pFrame -> Nleft == -1) ? pFrame->mvKeysUn[idxF].octave
                                              : (idxF < pFrame -> Nleft) ? pFrame->mvKeys[idxF].octave
                                                                         : pFrame -> mvKeysRight[idxF].octave;
    const float levelScaleFactor =  pFrame->mvScaleFactors[level];
    const int nLevels = pFrame->mnScaleLevels;

    mfMaxDistance = dist*levelScaleFactor;
    mfMinDistance = mfMaxDistance/pFrame->mvScaleFactors[nLevels-1];

    pFrame->mDescriptors.row(idxF).copyTo(mDescriptor);

    // YZ-U-SLAM: initialize reliability from the creating Frame observation.
    bool bHighRisk = false;
    if(pFrame && idxF >= 0)
    {
        if(idxF < static_cast<int>(pFrame->mvInDynamicMask.size()) && pFrame->mvInDynamicMask[idxF] != 0)
            bHighRisk = true;
        if(idxF < static_cast<int>(pFrame->mvSemanticRisk.size()) && pFrame->mvSemanticRisk[idxF] >= 0.5f)
            bHighRisk = true;
    }
    UpdateSemanticObservationNoLock(bHighRisk);

    // MapPoints can be created from Tracking and Local Mapping. This mutex avoid conflicts with id.
    unique_lock<mutex> lock(mpMap->mMutexPointCreation);
    mnId=nNextId++;
}

void MapPoint::SetWorldPos(const Eigen::Vector3f &Pos) {
    unique_lock<mutex> lock2(mGlobalMutex);
    unique_lock<mutex> lock(mMutexPos);
    mWorldPos = Pos;
}

Eigen::Vector3f MapPoint::GetWorldPos() {
    unique_lock<mutex> lock(mMutexPos);
    return mWorldPos;
}

Eigen::Vector3f MapPoint::GetNormal() {
    unique_lock<mutex> lock(mMutexPos);
    return mNormalVector;
}


KeyFrame* MapPoint::GetReferenceKeyFrame()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return mpRefKF;
}

void MapPoint::AddObservation(KeyFrame* pKF, int idx)
{
    if(!pKF || idx < 0 || idx >= pKF->N)
        return;

    unique_lock<mutex> lock(mMutexFeatures);

    tuple<int,int> indexes(-1,-1);
    const auto itObs = mObservations.find(pKF);
    const bool bNewKeyFrameObservation = itObs == mObservations.end();
    if(itObs != mObservations.end())
        indexes = itObs->second;

    bool bNewObservation = false;

    if(pKF->NLeft != -1 && idx >= pKF->NLeft)
    {
        if(get<1>(indexes) != idx)
        {
            if(get<1>(indexes) == -1)
                bNewObservation = true;
            get<1>(indexes) = idx;
        }
    }
    else
    {
        if(get<0>(indexes) != idx)
        {
            if(get<0>(indexes) == -1)
                bNewObservation = true;
            get<0>(indexes) = idx;
        }
    }

    mObservations[pKF] = indexes;

    if(bNewObservation)
    {
        if(!pKF->mpCamera2 && pKF->mvuRight[idx] >= 0)
            nObs += 2;
        else
            nObs++;
    }

    // Real keyframe evidence gradually replaces temporary recovery evidence.
    if(bNewKeyFrameObservation && mnRecoveryEvidenceCredits > 0)
        mnRecoveryEvidenceCredits--;

    // Rebuild reliability from the currently valid observation set. This
    // prevents duplicate AddObservation calls and later EraseObservation calls
    // from leaving stale semantic evidence behind.
    RecomputeSemanticReliabilityNoLock();
}

void MapPoint::EnterQuarantineNoLock()
{
    if (!SRMExperiment::kLifecycle) return;
    SRMExperiment::Record("map_isolated", mnId, 0, {mfStaticReliability});

    mbDynamicSuspended = true;
    mbRecoveryHighRiskStreak = false;
    mnQuarantineValidationSuccesses = 0;
    mnQuarantineValidationAttempts = 0;
    mnRecoveryEvidenceCredits = 0;
    mbReliabilityRetireRequested = false;
}

void MapPoint::RecomputeSemanticReliabilityNoLock()
{
    SRMExperiment::Timer srmTimer("time_map_evidence_ms", mnId);
    if (!SRMExperiment::kTemporalReliability) {
        mfStaticReliability = 1.0f;
        mnLowRiskObs = mnHighRiskObs = 0;
        mbDynamicSuspended = false;
        mbReliabilityRetireRequested = false;
        mnQuarantineValidationSuccesses = mnQuarantineValidationAttempts = 0;
        mnRecoveryEvidenceCredits = 0;
        return;
    }

    mnLowRiskObs = 0;
    mnHighRiskObs = 0;

    unsigned long maxKeyFrameId = 0;
    for(const auto &obs : mObservations)
    {
        if(obs.first)
            maxKeyFrameId = std::max(maxKeyFrameId, obs.first->mnId);
    }

    double weightedStaticEvidence = 0.0;
    double totalWeight = 0.0;

    for(const auto &obs : mObservations)
    {
        KeyFrame* pKF = obs.first;
        if(!pKF)
            continue;

        const double temporalWeight = std::pow(
            static_cast<double>(YZ_MP_HISTORY_DECAY),
            static_cast<double>(maxKeyFrameId - pKF->mnId));

        const int leftIndex = get<0>(obs.second);
        const int rightIndex = get<1>(obs.second);

        const auto accumulateEvidence =
            [&](const int featureIndex)
            {
                if(featureIndex < 0 || featureIndex >= pKF->N)
                    return;

                const float risk =
                    pKF->GetSemanticRisk(static_cast<size_t>(featureIndex));
                const bool highRisk = risk >= 0.5f;

                if(highRisk)
                    mnHighRiskObs++;
                else
                    mnLowRiskObs++;

                weightedStaticEvidence +=
                    temporalWeight * static_cast<double>(1.0f - YZClampReliability(risk));
                totalWeight += temporalWeight;
            };

        accumulateEvidence(leftIndex);
        accumulateEvidence(rightIndex);
    }

    // Successful frame-level validations are retained as temporary static
    // evidence. They prevent an immediately recovered point from being sent
    // back to quarantine before the next low-risk keyframe observation arrives.
    weightedStaticEvidence += static_cast<double>(mnRecoveryEvidenceCredits);
    totalWeight += static_cast<double>(mnRecoveryEvidenceCredits);

    if(totalWeight > 1e-9)
    {
        mfStaticReliability = YZClampReliability(
            static_cast<float>(weightedStaticEvidence / totalWeight));
    }
    else
    {
        mfStaticReliability = YZ_MP_INITIAL_RELIABILITY;
    }

    // Historical observations can place an active point into quarantine, but
    // they cannot recover it automatically. Recovery requires the dedicated
    // held-out-pose geometric validation path implemented in ORBmatcher.
    if(SRMExperiment::kLifecycle && !mbDynamicSuspended &&
       mnHighRiskObs >= YZ_MP_MIN_HIGH_RISK_OBS_TO_QUARANTINE &&
       mGeometryEvidence.Combine(mfStaticReliability) <= YZ_MP_QUARANTINE_THRESHOLD)
    {
        EnterQuarantineNoLock();
    }
    if (SRMExperiment::DetailedLogging())
        SRMExperiment::Record("map_evidence", mnId, maxKeyFrameId,
            {mfStaticReliability, double(mnLowRiskObs), double(mnHighRiskObs),
             double(mbDynamicSuspended), double(mbReliabilityRetireRequested)});
}

void MapPoint::UpdateSemanticObservationNoLock(bool bHighRisk)
{
    SRMExperiment::Timer srmTimer("time_map_evidence_ms", mnId);
    if (!SRMExperiment::kTemporalReliability) {
        mfStaticReliability = 1.0f;
        mnLowRiskObs = mnHighRiskObs = 0;
        mbDynamicSuspended = false;
        mbReliabilityRetireRequested = false;
        mnQuarantineValidationSuccesses = mnQuarantineValidationAttempts = 0;
        mnRecoveryEvidenceCredits = 0;
        return;
    }

    if(bHighRisk)
        mnHighRiskObs++;
    else
        mnLowRiskObs++;

    const float staticEvidence = bHighRisk ? 0.0f : 1.0f;
    mfStaticReliability = YZClampReliability(
        YZ_MP_FALLBACK_EMA_MEMORY * mfStaticReliability +
        (1.0f - YZ_MP_FALLBACK_EMA_MEMORY) * staticEvidence);

    if(SRMExperiment::kLifecycle && !mbDynamicSuspended &&
       mnHighRiskObs >= YZ_MP_MIN_HIGH_RISK_OBS_TO_QUARANTINE &&
       mGeometryEvidence.Combine(mfStaticReliability) <= YZ_MP_QUARANTINE_THRESHOLD)
    {
        EnterQuarantineNoLock();
    }
}

void MapPoint::AddSemanticObservation(bool bHighRisk)
{
    unique_lock<mutex> lock(mMutexFeatures);
    UpdateSemanticObservationNoLock(bHighRisk);
}

void MapPoint::AddSemanticObservation(KeyFrame* pKF, int idx)
{
    if(!pKF || idx < 0 || idx >= pKF->N)
        return;

    unique_lock<mutex> lock(mMutexFeatures);
    UpdateSemanticObservationNoLock(pKF->IsFeatureHighRisk(idx));
}

float MapPoint::GetStaticReliability()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return SRMExperiment::kTemporalReliability ? mGeometryEvidence.Combine(mfStaticReliability) : 1.0f;
}

int MapPoint::GetLowRiskObservations()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return mnLowRiskObs;
}

int MapPoint::GetHighRiskObservations()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return mnHighRiskObs;
}

bool MapPoint::IsDynamicSuspended()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return SRMExperiment::kLifecycle && mbDynamicSuspended;
}

void MapPoint::SetDynamicSuspended(bool bSuspended)
{
    if (!SRMExperiment::kLifecycle) return;

    unique_lock<mutex> lock(mMutexFeatures);
    if(bSuspended)
    {
        EnterQuarantineNoLock();
    }
    else
    {
        mbDynamicSuspended = false;
        mnQuarantineValidationSuccesses = 0;
        mnQuarantineValidationAttempts = 0;
        mnRecoveryEvidenceCredits = 0;
        mbReliabilityRetireRequested = false;
    }
}

MapPoint::ReliabilityState MapPoint::GetReliabilityState()
{
    unique_lock<mutex> lock(mMutexFeatures);
    if(mbBad)
        return ReliabilityState::Retired;
    if(SRMExperiment::kLifecycle && mbDynamicSuspended)
        return ReliabilityState::Quarantined;
    return ReliabilityState::Active;
}

bool MapPoint::IsActiveForOptimization()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return !mbBad && (!SRMExperiment::kLifecycle || !mbDynamicSuspended);
}

bool MapPoint::IsQuarantined()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return SRMExperiment::kLifecycle && !mbBad && mbDynamicSuspended;
}

bool MapPoint::ShouldRetireFromReliability()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return SRMExperiment::kLifecycle && !mbBad && mbReliabilityRetireRequested;
}

void MapPoint::RegisterIndependentEvidence(unsigned long frameId, float posterior)
{
    unique_lock<mutex> lock(mMutexFeatures);
    if(mbBad || mbDynamicSuspended || !mGeometryEvidence.Observe(frameId,posterior)) return;
    // Geometry can quarantine a semantic false negative too. Only evidence
    // collected without this point fitting the reference is committed here.
    if(mGeometryEvidence.count >= 6 && mGeometryEvidence.mean < 0.20f)
        EnterQuarantineNoLock();
}

void MapPoint::RegisterQuarantineValidation(unsigned long frameId, float posterior,
                                            bool bGeometryConsistent, bool highSemanticRisk)
{
    if (!SRMExperiment::kLifecycle) return;

    unique_lock<mutex> lock(mMutexFeatures);

    if(mbBad || !mbDynamicSuspended)
        return;

    if(mnLastRecoveryFrame != static_cast<unsigned long>(-1) && frameId <= mnLastRecoveryFrame)
        return;
    if(mnLastRecoveryFrame != static_cast<unsigned long>(-1) && frameId-mnLastRecoveryFrame > 5)
    {
        mnQuarantineValidationSuccesses = 0;
        mbRecoveryHighRiskStreak = false;
    }
    mnLastRecoveryFrame = frameId;

    mnQuarantineValidationAttempts++;

    if(bGeometryConsistent && std::isfinite(posterior) && posterior >= 0.75f)
    {
        mnQuarantineValidationSuccesses++;
        mbRecoveryHighRiskStreak = mbRecoveryHighRiskStreak || highSemanticRisk;
    }
    else
    {
        // Recovery requires consecutive trustworthy validations.
        mnQuarantineValidationSuccesses = 0;
        mbRecoveryHighRiskStreak = false;
    }

    // Semantic high risk demands longer confirmation, never permanent exclusion.
    const int required = mbRecoveryHighRiskStreak ? 6 : YZ_MP_RECOVERY_VALIDATIONS_REQUIRED;
    if(mnQuarantineValidationSuccesses >= required)
    {
        mbDynamicSuspended = false;
        mfStaticReliability = std::max(
            mfStaticReliability, YZ_MP_RECOVERY_RELIABILITY_FLOOR);
        mGeometryEvidence.mean = std::max(0.8f,posterior);
        mGeometryEvidence.count = 6;
        mGeometryEvidence.lastFrame = frameId;
        mnRecoveryEvidenceCredits = std::min(
            YZ_MP_MAX_RECOVERY_EVIDENCE_CREDITS,
            mnRecoveryEvidenceCredits + YZ_MP_RECOVERY_VALIDATIONS_REQUIRED);
        SRMExperiment::Record("map_recovered", mnId, 0, {mfStaticReliability});
        mnQuarantineValidationSuccesses = 0;
        mnQuarantineValidationAttempts = 0;
        mbReliabilityRetireRequested = false;
        return;
    }

    if(mnQuarantineValidationAttempts >=
       YZ_MP_RETIRE_VALIDATION_ATTEMPTS)
    {
        if (!mbReliabilityRetireRequested)
            SRMExperiment::Record("map_exit_request", mnId, 0,
                                  {mfStaticReliability, double(mnQuarantineValidationAttempts)});
        mbReliabilityRetireRequested = true;
    }
}

void MapPoint::EraseObservation(KeyFrame* pKF)
{
    bool bBad = false;
    {
        unique_lock<mutex> lock(mMutexFeatures);
        const auto itObs = mObservations.find(pKF);
        if(itObs != mObservations.end())
        {
            const tuple<int,int> indexes = itObs->second;
            const int leftIndex = get<0>(indexes);
            const int rightIndex = get<1>(indexes);

            if(leftIndex != -1)
            {
                if(!pKF->mpCamera2 && pKF->mvuRight[leftIndex] >= 0)
                    nObs -= 2;
                else
                    nObs--;
            }

            if(rightIndex != -1)
                nObs--;

            mObservations.erase(itObs);
            nObs = std::max(0, nObs);

            if(mpRefKF == pKF)
                mpRefKF = mObservations.empty() ? nullptr : mObservations.begin()->first;

            RecomputeSemanticReliabilityNoLock();

            if(nObs <= 2)
                bBad = true;
        }
    }

    if(bBad)
        SetBadFlag();
}


std::map<KeyFrame*, std::tuple<int,int>>  MapPoint::GetObservations()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return mObservations;
}

int MapPoint::Observations()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return nObs;
}

void MapPoint::SetBadFlag()
{
    map<KeyFrame*, tuple<int,int>> obs;
    {
        unique_lock<mutex> lock1(mMutexFeatures);
        unique_lock<mutex> lock2(mMutexPos);
        mbBad = true;
        mbDynamicSuspended = false;
        mbReliabilityRetireRequested = false;
        mnQuarantineValidationSuccesses = 0;
        mnQuarantineValidationAttempts = 0;
        mnRecoveryEvidenceCredits = 0;
        obs = mObservations;
        mObservations.clear();
    }
    for(map<KeyFrame*, tuple<int,int>>::iterator mit=obs.begin(), mend=obs.end(); mit!=mend; mit++)
    {
        KeyFrame* pKF = mit->first;
        int leftIndex = get<0>(mit -> second), rightIndex = get<1>(mit -> second);
        if(leftIndex != -1){
            pKF->EraseMapPointMatch(leftIndex);
        }
        if(rightIndex != -1){
            pKF->EraseMapPointMatch(rightIndex);
        }
    }

    mpMap->EraseMapPoint(this);
}

MapPoint* MapPoint::GetReplaced()
{
    unique_lock<mutex> lock1(mMutexFeatures);
    unique_lock<mutex> lock2(mMutexPos);
    return mpReplaced;
}

void MapPoint::Replace(MapPoint* pMP)
{
    if(pMP->mnId==this->mnId)
        return;

    int nvisible, nfound;
    map<KeyFrame*,tuple<int,int>> obs;
    {
        unique_lock<mutex> lock1(mMutexFeatures);
        unique_lock<mutex> lock2(mMutexPos);
        obs=mObservations;
        mObservations.clear();
        mbBad = true;
        mbDynamicSuspended = false;
        mbReliabilityRetireRequested = false;
        mnQuarantineValidationSuccesses = 0;
        mnQuarantineValidationAttempts = 0;
        mnRecoveryEvidenceCredits = 0;
        nvisible = mnVisible;
        nfound = mnFound;
        mpReplaced = pMP;
    }

    for(map<KeyFrame*,tuple<int,int>>::iterator mit=obs.begin(), mend=obs.end(); mit!=mend; mit++)
    {
        // Replace measurement in keyframe
        KeyFrame* pKF = mit->first;

        tuple<int,int> indexes = mit -> second;
        int leftIndex = get<0>(indexes), rightIndex = get<1>(indexes);

        if(!pMP->IsInKeyFrame(pKF))
        {
            if(leftIndex != -1){
                pKF->ReplaceMapPointMatch(leftIndex, pMP);
                pMP->AddObservation(pKF,leftIndex);
            }
            if(rightIndex != -1){
                pKF->ReplaceMapPointMatch(rightIndex, pMP);
                pMP->AddObservation(pKF,rightIndex);
            }
        }
        else
        {
            if(leftIndex != -1){
                pKF->EraseMapPointMatch(leftIndex);
            }
            if(rightIndex != -1){
                pKF->EraseMapPointMatch(rightIndex);
            }
        }
    }
    pMP->IncreaseFound(nfound);
    pMP->IncreaseVisible(nvisible);
    pMP->ComputeDistinctiveDescriptors();

    mpMap->EraseMapPoint(this);
}

bool MapPoint::isBad()
{
    unique_lock<mutex> lock1(mMutexFeatures,std::defer_lock);
    unique_lock<mutex> lock2(mMutexPos,std::defer_lock);
    lock(lock1, lock2);

    return mbBad;
}

void MapPoint::IncreaseVisible(int n)
{
    unique_lock<mutex> lock(mMutexFeatures);
    mnVisible+=n;
}

void MapPoint::IncreaseFound(int n)
{
    unique_lock<mutex> lock(mMutexFeatures);
    mnFound+=n;
}

float MapPoint::GetFoundRatio()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return static_cast<float>(mnFound)/mnVisible;
}

void MapPoint::ComputeDistinctiveDescriptors()
{
    // Retrieve all observed descriptors
    vector<cv::Mat> vDescriptors;

    map<KeyFrame*,tuple<int,int>> observations;

    {
        unique_lock<mutex> lock1(mMutexFeatures);
        if(mbBad)
            return;
        observations=mObservations;
    }

    if(observations.empty())
        return;

    vDescriptors.reserve(observations.size());

    for(map<KeyFrame*,tuple<int,int>>::iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
    {
        KeyFrame* pKF = mit->first;

        if(!pKF->isBad()){
            tuple<int,int> indexes = mit -> second;
            int leftIndex = get<0>(indexes), rightIndex = get<1>(indexes);

            if(leftIndex != -1){
                vDescriptors.push_back(pKF->mDescriptors.row(leftIndex));
            }
            if(rightIndex != -1){
                vDescriptors.push_back(pKF->mDescriptors.row(rightIndex));
            }
        }
    }

    if(vDescriptors.empty())
        return;

    // Compute distances between them
    const size_t N = vDescriptors.size();

    float Distances[N][N];
    for(size_t i=0;i<N;i++)
    {
        Distances[i][i]=0;
        for(size_t j=i+1;j<N;j++)
        {
            int distij = ORBmatcher::DescriptorDistance(vDescriptors[i],vDescriptors[j]);
            Distances[i][j]=distij;
            Distances[j][i]=distij;
        }
    }

    // Take the descriptor with least median distance to the rest
    int BestMedian = INT_MAX;
    int BestIdx = 0;
    for(size_t i=0;i<N;i++)
    {
        vector<int> vDists(Distances[i],Distances[i]+N);
        sort(vDists.begin(),vDists.end());
        int median = vDists[0.5*(N-1)];

        if(median<BestMedian)
        {
            BestMedian = median;
            BestIdx = i;
        }
    }

    {
        unique_lock<mutex> lock(mMutexFeatures);
        mDescriptor = vDescriptors[BestIdx].clone();
    }
}

cv::Mat MapPoint::GetDescriptor()
{
    unique_lock<mutex> lock(mMutexFeatures);
    return mDescriptor.clone();
}

tuple<int,int> MapPoint::GetIndexInKeyFrame(KeyFrame *pKF)
{
    unique_lock<mutex> lock(mMutexFeatures);
    if(mObservations.count(pKF))
        return mObservations[pKF];
    else
        return tuple<int,int>(-1,-1);
}

bool MapPoint::IsInKeyFrame(KeyFrame *pKF)
{
    unique_lock<mutex> lock(mMutexFeatures);
    return (mObservations.count(pKF));
}

void MapPoint::UpdateNormalAndDepth()
{
    map<KeyFrame*,tuple<int,int>> observations;
    KeyFrame* pRefKF;
    Eigen::Vector3f Pos;
    {
        unique_lock<mutex> lock1(mMutexFeatures);
        unique_lock<mutex> lock2(mMutexPos);
        if(mbBad)
            return;
        observations = mObservations;
        pRefKF = mpRefKF;
        Pos = mWorldPos;
    }

    if(observations.empty())
        return;

    Eigen::Vector3f normal;
    normal.setZero();
    int n=0;
    for(map<KeyFrame*,tuple<int,int>>::iterator mit=observations.begin(), mend=observations.end(); mit!=mend; mit++)
    {
        KeyFrame* pKF = mit->first;

        tuple<int,int> indexes = mit -> second;
        int leftIndex = get<0>(indexes), rightIndex = get<1>(indexes);

        if(leftIndex != -1){
            Eigen::Vector3f Owi = pKF->GetCameraCenter();
            Eigen::Vector3f normali = Pos - Owi;
            normal = normal + normali / normali.norm();
            n++;
        }
        if(rightIndex != -1){
            Eigen::Vector3f Owi = pKF->GetRightCameraCenter();
            Eigen::Vector3f normali = Pos - Owi;
            normal = normal + normali / normali.norm();
            n++;
        }
    }

    Eigen::Vector3f PC = Pos - pRefKF->GetCameraCenter();
    const float dist = PC.norm();

    tuple<int ,int> indexes = observations[pRefKF];
    int leftIndex = get<0>(indexes), rightIndex = get<1>(indexes);
    int level;
    if(pRefKF -> NLeft == -1){
        level = pRefKF->mvKeysUn[leftIndex].octave;
    }
    else if(leftIndex != -1){
        level = pRefKF -> mvKeys[leftIndex].octave;
    }
    else{
        level = pRefKF -> mvKeysRight[rightIndex - pRefKF -> NLeft].octave;
    }

    //const int level = pRefKF->mvKeysUn[observations[pRefKF]].octave;
    const float levelScaleFactor =  pRefKF->mvScaleFactors[level];
    const int nLevels = pRefKF->mnScaleLevels;

    {
        unique_lock<mutex> lock3(mMutexPos);
        mfMaxDistance = dist*levelScaleFactor;
        mfMinDistance = mfMaxDistance/pRefKF->mvScaleFactors[nLevels-1];
        mNormalVector = normal/n;
    }
}

void MapPoint::SetNormalVector(const Eigen::Vector3f& normal)
{
    unique_lock<mutex> lock3(mMutexPos);
    mNormalVector = normal;
}

float MapPoint::GetMinDistanceInvariance()
{
    unique_lock<mutex> lock(mMutexPos);
    return 0.8f * mfMinDistance;
}

float MapPoint::GetMaxDistanceInvariance()
{
    unique_lock<mutex> lock(mMutexPos);
    return 1.2f * mfMaxDistance;
}

int MapPoint::PredictScale(const float &currentDist, KeyFrame* pKF)
{
    float ratio;
    {
        unique_lock<mutex> lock(mMutexPos);
        ratio = mfMaxDistance/currentDist;
    }

    int nScale = ceil(log(ratio)/pKF->mfLogScaleFactor);
    if(nScale<0)
        nScale = 0;
    else if(nScale>=pKF->mnScaleLevels)
        nScale = pKF->mnScaleLevels-1;

    return nScale;
}

int MapPoint::PredictScale(const float &currentDist, Frame* pF)
{
    float ratio;
    {
        unique_lock<mutex> lock(mMutexPos);
        ratio = mfMaxDistance/currentDist;
    }

    int nScale = ceil(log(ratio)/pF->mfLogScaleFactor);
    if(nScale<0)
        nScale = 0;
    else if(nScale>=pF->mnScaleLevels)
        nScale = pF->mnScaleLevels-1;

    return nScale;
}

void MapPoint::PrintObservations()
{
    cout << "MP_OBS: MP " << mnId << endl;
    for(map<KeyFrame*,tuple<int,int>>::iterator mit=mObservations.begin(), mend=mObservations.end(); mit!=mend; mit++)
    {
        KeyFrame* pKFi = mit->first;
        tuple<int,int> indexes = mit->second;
        int leftIndex = get<0>(indexes), rightIndex = get<1>(indexes);
        cout << "--OBS in KF " << pKFi->mnId << " in map " << pKFi->GetMap()->GetId() << endl;
    }
}

Map* MapPoint::GetMap()
{
    unique_lock<mutex> lock(mMutexMap);
    return mpMap;
}

void MapPoint::UpdateMap(Map* pMap)
{
    unique_lock<mutex> lock(mMutexMap);
    mpMap = pMap;
}

void MapPoint::PreSave(set<KeyFrame*>& spKF,set<MapPoint*>& spMP)
{
    mBackupReplacedId = -1;
    if(mpReplaced && spMP.find(mpReplaced) != spMP.end())
        mBackupReplacedId = mpReplaced->mnId;

    mBackupObservationsId1.clear();
    mBackupObservationsId2.clear();
    // Save the id and position in each KF that observes this point. Do not
    // erase from mObservations while iterating the same container.
    vector<KeyFrame*> vpObservationsToErase;
    for(const auto &observation : mObservations)
    {
        KeyFrame* pKFi = observation.first;
        if(spKF.find(pKFi) != spKF.end())
        {
            mBackupObservationsId1[pKFi->mnId] = get<0>(observation.second);
            mBackupObservationsId2[pKFi->mnId] = get<1>(observation.second);
        }
        else
        {
            vpObservationsToErase.push_back(pKFi);
        }
    }

    for(KeyFrame* pKFi : vpObservationsToErase)
        EraseObservation(pKFi);

    // Save the id of the reference KF
    if(spKF.find(mpRefKF) != spKF.end())
    {
        mBackupRefKFId = mpRefKF->mnId;
    }
}

void MapPoint::PostLoad(map<long unsigned int, KeyFrame*>& mpKFid, map<long unsigned int, MapPoint*>& mpMPid)
{
    mpRefKF = mpKFid[mBackupRefKFId];
    if(!mpRefKF)
    {
        cout << "ERROR: MP without KF reference " << mBackupRefKFId << "; Num obs: " << nObs << endl;
    }
    mpReplaced = static_cast<MapPoint*>(NULL);
    if(mBackupReplacedId>=0)
    {
        map<long unsigned int, MapPoint*>::iterator it = mpMPid.find(mBackupReplacedId);
        if (it != mpMPid.end())
            mpReplaced = it->second;
    }

    mObservations.clear();

    for(map<long unsigned int, int>::const_iterator it = mBackupObservationsId1.begin(), end = mBackupObservationsId1.end(); it != end; ++it)
    {
        KeyFrame* pKFi = mpKFid[it->first];
        map<long unsigned int, int>::const_iterator it2 = mBackupObservationsId2.find(it->first);
        std::tuple<int, int> indexes = tuple<int,int>(it->second,it2->second);
        if(pKFi)
        {
           mObservations[pKFi] = indexes;
        }
    }

    mBackupObservationsId1.clear();
    mBackupObservationsId2.clear();

    mnQuarantineValidationSuccesses = 0;
    mnQuarantineValidationAttempts = 0;
    mnRecoveryEvidenceCredits = std::max(
        0, std::min(YZ_MP_MAX_RECOVERY_EVIDENCE_CREDITS,
                    mnRecoveryEvidenceCredits));
    mbReliabilityRetireRequested = false;
    RecomputeSemanticReliabilityNoLock();
}

} //namespace ORB_SLAM
