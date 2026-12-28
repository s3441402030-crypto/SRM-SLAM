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

#include "FrameDrawer.h"
#include "Tracking.h"

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include <mutex>
#include <sstream>

namespace ORB_SLAM3
{

namespace
{
// Paper visualization: draw only one out of every N suppressed high-risk raw features.
// Tracked high-risk features are still drawn every time. Increase to 8/10 if red points are still too dense.
const int YZ_RAW_HIGH_RISK_DRAW_STEP = 5;
}

FrameDrawer::FrameDrawer(Atlas* pAtlas):both(false),mpAtlas(pAtlas)
{
    mState=Tracking::SYSTEM_NOT_READY;
    mIm = cv::Mat(480,640,CV_8UC3, cv::Scalar(0,0,0));
    mImRight = cv::Mat(480,640,CV_8UC3, cv::Scalar(0,0,0));

    mnTracked = 0;
    mnTrackedVO = 0;
    mnTrackedHighRisk = 0;
    mnTrackedLowRisk = 0;
    mnTrackedVOHighRisk = 0;
    mnTrackedVOLowRisk = 0;
    mnRawHighRisk = 0;
    mnSuppressedHighRisk = 0;
}

cv::Mat FrameDrawer::DrawFrame(float imageScale)
{
    cv::Mat im;
    vector<cv::KeyPoint> vIniKeys; // Initialization: KeyPoints in reference frame
    vector<int> vMatches; // Initialization: correspondeces with reference keypoints
    vector<cv::KeyPoint> vCurrentKeys; // KeyPoints in current frame
    vector<bool> vbVO, vbMap; // Tracked MapPoints in current frame
    vector<unsigned char> vCurrentInDynamicMask; // 0 low-risk, 1 high-risk
    vector<pair<cv::Point2f, cv::Point2f> > vTracks;
    int state; // Tracking state
    vector<float> vCurrentDepth;
    float thDepth;

    Frame currentFrame;
    vector<MapPoint*> vpLocalMap;
    vector<cv::KeyPoint> vMatchesKeys;
    vector<MapPoint*> vpMatchedMPs;
    vector<cv::KeyPoint> vOutlierKeys;
    vector<MapPoint*> vpOutlierMPs;
    map<long unsigned int, cv::Point2f> mProjectPoints;
    map<long unsigned int, cv::Point2f> mMatchedInImage;

    cv::Scalar standardColor(0,255,0);

    // Copy variables within scoped mutex.
    {
        unique_lock<mutex> lock(mMutex);
        state=mState;
        if(mState==Tracking::SYSTEM_NOT_READY)
            mState=Tracking::NO_IMAGES_YET;

        mIm.copyTo(im);

        if(mState==Tracking::NOT_INITIALIZED)
        {
            vCurrentKeys = mvCurrentKeys;
            vIniKeys = mvIniKeys;
            vMatches = mvIniMatches;
            vTracks = mvTracks;
        }
        else if(mState==Tracking::OK)
        {
            vCurrentKeys = mvCurrentKeys;
            vbVO = mvbVO;
            vbMap = mvbMap;
            vCurrentInDynamicMask = mvCurrentInDynamicMask;

            currentFrame = mCurrentFrame;
            vpLocalMap = mvpLocalMap;
            vMatchesKeys = mvMatchedKeys;
            vpMatchedMPs = mvpMatchedMPs;
            vOutlierKeys = mvOutlierKeys;
            vpOutlierMPs = mvpOutlierMPs;
            mProjectPoints = mmProjectPoints;
            mMatchedInImage = mmMatchedInImage;

            vCurrentDepth = mvCurrentDepth;
            thDepth = mThDepth;
        }
        else if(mState==Tracking::LOST)
        {
            vCurrentKeys = mvCurrentKeys;
            vCurrentInDynamicMask = mvCurrentInDynamicMask;
        }
    }

    if(imageScale != 1.f)
    {
        int imWidth = im.cols / imageScale;
        int imHeight = im.rows / imageScale;
        cv::resize(im, im, cv::Size(imWidth, imHeight));
    }

    if(im.channels()<3)
        cvtColor(im,im,cv::COLOR_GRAY2BGR);

    // Draw.
    if(state==Tracking::NOT_INITIALIZED)
    {
        for(unsigned int i=0; i<vMatches.size(); i++)
        {
            if(vMatches[i]>=0)
            {
                cv::Point2f pt1,pt2;
                if(imageScale != 1.f)
                {
                    pt1 = vIniKeys[i].pt / imageScale;
                    pt2 = vCurrentKeys[vMatches[i]].pt / imageScale;
                }
                else
                {
                    pt1 = vIniKeys[i].pt;
                    pt2 = vCurrentKeys[vMatches[i]].pt;
                }
                cv::line(im,pt1,pt2,standardColor);
            }
        }
        for(vector<pair<cv::Point2f, cv::Point2f> >::iterator it=vTracks.begin(); it!=vTracks.end(); it++)
        {
            cv::Point2f pt1,pt2;
            if(imageScale != 1.f)
            {
                pt1 = (*it).first / imageScale;
                pt2 = (*it).second / imageScale;
            }
            else
            {
                pt1 = (*it).first;
                pt2 = (*it).second;
            }
            cv::line(im,pt1,pt2, standardColor,5);
        }
    }
    else if(state==Tracking::OK)
    {
        mnTracked=0;
        mnTrackedVO=0;
        mnTrackedHighRisk = 0;
        mnTrackedLowRisk = 0;
        mnTrackedVOHighRisk = 0;
        mnTrackedVOLowRisk = 0;
        mnRawHighRisk = 0;
        mnSuppressedHighRisk = 0;

        const float rLow = 4.f;
        const float rHigh = 6.f;
        const cv::Scalar lowRiskColor(0,255,0);      // green
        const cv::Scalar highRiskColor(0,0,255);    // red

        const int n = vCurrentKeys.size();

        // Pass 1: draw all high-risk raw features, even if they are not MapPoints.
        // This is important after adaptive gating/no-dynamic-MP: high-risk features may be
        // suppressed from optimization and map creation, but they still need to be visible
        // for paper figures.
        for(int i=0; i<n; i++)
        {
            const bool bHighRisk = (i < (int)vCurrentInDynamicMask.size() && vCurrentInDynamicMask[i] != 0);
            if(!bHighRisk)
                continue;

            cv::Point2f point = (imageScale != 1.f) ? vCurrentKeys[i].pt / imageScale : vCurrentKeys[i].pt;
            cv::Point2f pt1(point.x-rHigh, point.y-rHigh);
            cv::Point2f pt2(point.x+rHigh, point.y+rHigh);

            bool bTracked = false;
            bool bTrackedMap = false;
            bool bTrackedVO = false;
            if(i < (int)vbMap.size() && i < (int)vbVO.size())
            {
                bTrackedMap = vbMap[i];
                bTrackedVO = vbVO[i];
                bTracked = bTrackedMap || bTrackedVO;
            }

            // Count every high-risk raw feature, but only draw a sampled subset of
            // suppressed raw features to avoid a dense red block in paper screenshots.
            mnRawHighRisk++;
            if(!bTracked)
                mnSuppressedHighRisk++;

            const bool bDrawThisSuppressedRaw =
                    bTracked || YZ_RAW_HIGH_RISK_DRAW_STEP <= 1 ||
                    (i % YZ_RAW_HIGH_RISK_DRAW_STEP == 0);

            if(!bDrawThisSuppressedRaw)
                continue;

            // Red box: high-risk raw feature.
            // Filled red dot: this feature still has a matched MapPoint/VO observation.
            // Small red cross: this feature is detected but suppressed from optimization/map.
            cv::rectangle(im, pt1, pt2, highRiskColor, bTracked ? 2 : 1);
            if(bTracked)
            {
                cv::circle(im, point, 3, highRiskColor, -1);
                if(bTrackedMap)
                {
                    mnTracked++;
                    mnTrackedHighRisk++;
                }
                else
                {
                    mnTrackedVO++;
                    mnTrackedVOHighRisk++;
                }
            }
            else
            {
                cv::line(im, cv::Point2f(point.x-3, point.y-3), cv::Point2f(point.x+3, point.y+3), highRiskColor, 1);
                cv::line(im, cv::Point2f(point.x-3, point.y+3), cv::Point2f(point.x+3, point.y-3), highRiskColor, 1);
            }
        }

        // Pass 2: draw low-risk tracked features as green constraints.
        for(int i=0; i<n; i++)
        {
            if(i >= (int)vbVO.size() || i >= (int)vbMap.size())
                continue;

            const bool bHighRisk = (i < (int)vCurrentInDynamicMask.size() && vCurrentInDynamicMask[i] != 0);
            if(bHighRisk)
                continue;

            if(vbVO[i] || vbMap[i])
            {
                cv::Point2f point = (imageScale != 1.f) ? vCurrentKeys[i].pt / imageScale : vCurrentKeys[i].pt;
                cv::Point2f pt1(point.x-rLow, point.y-rLow);
                cv::Point2f pt2(point.x+rLow, point.y+rLow);

                cv::rectangle(im, pt1, pt2, lowRiskColor, 1);
                cv::circle(im, point, 2, lowRiskColor, -1);

                if(vbMap[i])
                {
                    mnTracked++;
                    mnTrackedLowRisk++;
                }
                else
                {
                    mnTrackedVO++;
                    mnTrackedVOLowRisk++;
                }
            }
        }

        // Compact legend for screenshots used in the paper.
        cv::putText(im, "Green: low-risk tracked   Red: sampled high-risk/suppressed",
                    cv::Point(10, 25), cv::FONT_HERSHEY_PLAIN, 1.2,
                    cv::Scalar(255,255,255), 2, 8);
    }

    cv::Mat imWithInfo;
    DrawTextInfo(im,state, imWithInfo);

    return imWithInfo;
}

cv::Mat FrameDrawer::DrawRightFrame(float imageScale)
{
    cv::Mat im;
    vector<cv::KeyPoint> vIniKeys;
    vector<int> vMatches;
    vector<cv::KeyPoint> vCurrentKeys;
    vector<bool> vbVO, vbMap;
    vector<unsigned char> vCurrentInDynamicMask;
    int state;

    {
        unique_lock<mutex> lock(mMutex);
        state=mState;
        if(mState==Tracking::SYSTEM_NOT_READY)
            mState=Tracking::NO_IMAGES_YET;

        mImRight.copyTo(im);

        if(mState==Tracking::NOT_INITIALIZED)
        {
            vCurrentKeys = mvCurrentKeysRight;
            vIniKeys = mvIniKeys;
            vMatches = mvIniMatches;
        }
        else if(mState==Tracking::OK)
        {
            vCurrentKeys = mvCurrentKeysRight;
            vbVO = mvbVO;
            vbMap = mvbMap;
            vCurrentInDynamicMask = mvCurrentInDynamicMask;
        }
        else if(mState==Tracking::LOST)
        {
            vCurrentKeys = mvCurrentKeysRight;
        }
    }

    if(imageScale != 1.f)
    {
        int imWidth = im.cols / imageScale;
        int imHeight = im.rows / imageScale;
        cv::resize(im, im, cv::Size(imWidth, imHeight));
    }

    if(im.channels()<3)
        cvtColor(im,im,cv::COLOR_GRAY2BGR);

    if(state==Tracking::NOT_INITIALIZED)
    {
        for(unsigned int i=0; i<vMatches.size(); i++)
        {
            if(vMatches[i]>=0)
            {
                cv::Point2f pt1,pt2;
                if(imageScale != 1.f)
                {
                    pt1 = vIniKeys[i].pt / imageScale;
                    pt2 = vCurrentKeys[vMatches[i]].pt / imageScale;
                }
                else
                {
                    pt1 = vIniKeys[i].pt;
                    pt2 = vCurrentKeys[vMatches[i]].pt;
                }
                cv::line(im,pt1,pt2,cv::Scalar(0,255,0));
            }
        }
    }
    else if(state==Tracking::OK)
    {
        mnTracked=0;
        mnTrackedVO=0;
        mnTrackedHighRisk = 0;
        mnTrackedLowRisk = 0;
        mnTrackedVOHighRisk = 0;
        mnTrackedVOLowRisk = 0;
        mnRawHighRisk = 0;
        mnSuppressedHighRisk = 0;

        const float rLow = 4.f;
        const float rHigh = 6.f;
        const cv::Scalar lowRiskColor(0,255,0);
        const cv::Scalar highRiskColor(0,0,255);
        const int n = mvCurrentKeysRight.size();
        const int Nleft = mvCurrentKeys.size();

        // Right image visualization. Risk labels are indexed by the combined frame index.
        for(int i=0; i<n; i++)
        {
            const int idx = i + Nleft;
            const bool bHighRisk = (idx < (int)vCurrentInDynamicMask.size() && vCurrentInDynamicMask[idx] != 0);
            if(!bHighRisk)
                continue;

            cv::Point2f point = (imageScale != 1.f) ? mvCurrentKeysRight[i].pt / imageScale : mvCurrentKeysRight[i].pt;
            cv::Point2f pt1(point.x-rHigh, point.y-rHigh);
            cv::Point2f pt2(point.x+rHigh, point.y+rHigh);

            bool bTracked = false;
            bool bTrackedMap = false;
            bool bTrackedVO = false;
            if(idx < (int)vbMap.size() && idx < (int)vbVO.size())
            {
                bTrackedMap = vbMap[idx];
                bTrackedVO = vbVO[idx];
                bTracked = bTrackedMap || bTrackedVO;
            }

            // Count every high-risk raw feature, but only draw a sampled subset of
            // suppressed raw features to avoid a dense red block in paper screenshots.
            mnRawHighRisk++;
            if(!bTracked)
                mnSuppressedHighRisk++;

            const bool bDrawThisSuppressedRaw =
                    bTracked || YZ_RAW_HIGH_RISK_DRAW_STEP <= 1 ||
                    (idx % YZ_RAW_HIGH_RISK_DRAW_STEP == 0);

            if(!bDrawThisSuppressedRaw)
                continue;

            cv::rectangle(im, pt1, pt2, highRiskColor, bTracked ? 2 : 1);
            if(bTracked)
            {
                cv::circle(im, point, 3, highRiskColor, -1);
                if(bTrackedMap)
                {
                    mnTracked++;
                    mnTrackedHighRisk++;
                }
                else
                {
                    mnTrackedVO++;
                    mnTrackedVOHighRisk++;
                }
            }
            else
            {
                cv::line(im, cv::Point2f(point.x-3, point.y-3), cv::Point2f(point.x+3, point.y+3), highRiskColor, 1);
                cv::line(im, cv::Point2f(point.x-3, point.y+3), cv::Point2f(point.x+3, point.y-3), highRiskColor, 1);
            }
        }

        for(int i=0; i<n; i++)
        {
            const int idx = i + Nleft;
            if(idx >= (int)vbVO.size() || idx >= (int)vbMap.size())
                continue;

            const bool bHighRisk = (idx < (int)vCurrentInDynamicMask.size() && vCurrentInDynamicMask[idx] != 0);
            if(bHighRisk)
                continue;

            if(vbVO[idx] || vbMap[idx])
            {
                cv::Point2f point = (imageScale != 1.f) ? mvCurrentKeysRight[i].pt / imageScale : mvCurrentKeysRight[i].pt;
                cv::Point2f pt1(point.x-rLow, point.y-rLow);
                cv::Point2f pt2(point.x+rLow, point.y+rLow);

                cv::rectangle(im, pt1, pt2, lowRiskColor, 1);
                cv::circle(im, point, 2, lowRiskColor, -1);

                if(vbMap[idx])
                {
                    mnTracked++;
                    mnTrackedLowRisk++;
                }
                else
                {
                    mnTrackedVO++;
                    mnTrackedVOLowRisk++;
                }
            }
        }

        cv::putText(im, "Green: low-risk tracked   Red: sampled high-risk/suppressed",
                    cv::Point(10, 25), cv::FONT_HERSHEY_PLAIN, 1.2,
                    cv::Scalar(255,255,255), 2, 8);
    }

    cv::Mat imWithInfo;
    DrawTextInfo(im,state, imWithInfo);

    return imWithInfo;
}

void FrameDrawer::DrawTextInfo(cv::Mat &im, int nState, cv::Mat &imText)
{
    stringstream s;
    if(nState==Tracking::NO_IMAGES_YET)
        s << " WAITING FOR IMAGES";
    else if(nState==Tracking::NOT_INITIALIZED)
        s << " TRYING TO INITIALIZE ";
    else if(nState==Tracking::OK)
    {
        if(!mbOnlyTracking)
            s << "SLAM MODE |  ";
        else
            s << "LOCALIZATION | ";
        int nMaps = mpAtlas->CountMaps();
        int nKFs = mpAtlas->KeyFramesInMap();
        int nMPs = mpAtlas->MapPointsInMap();
        const int nTrackedHighRisk = mnTrackedHighRisk + mnTrackedVOHighRisk;
        const int nTrackedLowRisk = mnTrackedLowRisk + mnTrackedVOLowRisk;

        s << "Maps: " << nMaps << ", KFs: " << nKFs << ", MPs: " << nMPs
          << ", Matches: " << mnTracked;
        if(mnTrackedVO>0)
            s << ", + VO matches: " << mnTrackedVO;
        s << ", Low-risk tracked: " << nTrackedLowRisk
          << ", High-risk raw: " << mnRawHighRisk
          << ", Suppressed: " << mnSuppressedHighRisk;
        if(nTrackedHighRisk > 0)
            s << ", Weak: " << nTrackedHighRisk;
    }
    else if(nState==Tracking::LOST)
    {
        s << " TRACK LOST. TRYING TO RELOCALIZE ";
    }
    else if(nState==Tracking::SYSTEM_NOT_READY)
    {
        s << " LOADING ORB VOCABULARY. PLEASE WAIT...";
    }

    int baseline=0;
    cv::Size textSize = cv::getTextSize(s.str(),cv::FONT_HERSHEY_PLAIN,1,1,&baseline);

    imText = cv::Mat(im.rows+textSize.height+10,im.cols,im.type());
    im.copyTo(imText.rowRange(0,im.rows).colRange(0,im.cols));
    imText.rowRange(im.rows,imText.rows) = cv::Mat::zeros(textSize.height+10,im.cols,im.type());
    cv::putText(imText,s.str(),cv::Point(5,imText.rows-5),cv::FONT_HERSHEY_PLAIN,1,cv::Scalar(255,255,255),1,8);
}

void FrameDrawer::Update(Tracking *pTracker)
{
    unique_lock<mutex> lock(mMutex);
    pTracker->mImGray.copyTo(mIm);
    mvCurrentKeys=pTracker->mCurrentFrame.mvKeys;
    mvCurrentInDynamicMask = pTracker->mCurrentFrame.mvInDynamicMask;
    mThDepth = pTracker->mCurrentFrame.mThDepth;
    mvCurrentDepth = pTracker->mCurrentFrame.mvDepth;

    if(both)
    {
        mvCurrentKeysRight = pTracker->mCurrentFrame.mvKeysRight;
        pTracker->mImRight.copyTo(mImRight);
        N = mvCurrentKeys.size() + mvCurrentKeysRight.size();
    }
    else
    {
        N = mvCurrentKeys.size();
    }

    if((int)mvCurrentInDynamicMask.size() < N)
        mvCurrentInDynamicMask.resize(N, 0);

    mvbVO = vector<bool>(N,false);
    mvbMap = vector<bool>(N,false);

    mnTracked = 0;
    mnTrackedVO = 0;
    mnTrackedHighRisk = 0;
    mnTrackedLowRisk = 0;
    mnTrackedVOHighRisk = 0;
    mnTrackedVOLowRisk = 0;
    mnRawHighRisk = 0;
    mnSuppressedHighRisk = 0;

    mbOnlyTracking = pTracker->mbOnlyTracking;

    // Variables for the new visualization.
    mCurrentFrame = pTracker->mCurrentFrame;
    mmProjectPoints = mCurrentFrame.mmProjectPoints;
    mmMatchedInImage.clear();

    mvpLocalMap = pTracker->GetLocalMapMPS();
    mvMatchedKeys.clear();
    mvMatchedKeys.reserve(N);
    mvpMatchedMPs.clear();
    mvpMatchedMPs.reserve(N);
    mvOutlierKeys.clear();
    mvOutlierKeys.reserve(N);
    mvpOutlierMPs.clear();
    mvpOutlierMPs.reserve(N);

    if(pTracker->mLastProcessedState==Tracking::NOT_INITIALIZED)
    {
        mvIniKeys=pTracker->mInitialFrame.mvKeys;
        mvIniMatches=pTracker->mvIniMatches;
    }
    else if(pTracker->mLastProcessedState==Tracking::OK)
    {
        for(int i=0;i<N;i++)
        {
            if(i >= (int)pTracker->mCurrentFrame.mvpMapPoints.size())
                continue;

            MapPoint* pMP = pTracker->mCurrentFrame.mvpMapPoints[i];
            if(pMP)
            {
                if(i < (int)pTracker->mCurrentFrame.mvbOutlier.size() && !pTracker->mCurrentFrame.mvbOutlier[i])
                {
                    if(pMP->Observations()>0)
                        mvbMap[i]=true;
                    else
                        mvbVO[i]=true;

                    if(i < (int)mvCurrentKeys.size())
                        mmMatchedInImage[pMP->mnId] = mvCurrentKeys[i].pt;
                    else if((i - (int)mvCurrentKeys.size()) >= 0 && (i - (int)mvCurrentKeys.size()) < (int)mvCurrentKeysRight.size())
                        mmMatchedInImage[pMP->mnId] = mvCurrentKeysRight[i - (int)mvCurrentKeys.size()].pt;
                }
                else
                {
                    mvpOutlierMPs.push_back(pMP);
                    if(i < (int)mvCurrentKeys.size())
                        mvOutlierKeys.push_back(mvCurrentKeys[i]);
                    else if((i - (int)mvCurrentKeys.size()) >= 0 && (i - (int)mvCurrentKeys.size()) < (int)mvCurrentKeysRight.size())
                        mvOutlierKeys.push_back(mvCurrentKeysRight[i - (int)mvCurrentKeys.size()]);
                }
            }
        }
    }
    mState=static_cast<int>(pTracker->mLastProcessedState);
}

} // namespace ORB_SLAM3