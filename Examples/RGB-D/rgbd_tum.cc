/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez,
* José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós,
* University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under
* the terms of the GNU General Public License as published by the Free Software
* Foundation, either version 3 of the License, or (at your option) any later version.
*/

#include <iostream>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <unistd.h>

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <System.h>

using namespace std;

// ------------------------------------------------------------
// Viewer 开关
// true  = 启动 Pangolin Viewer，可视化地图和相机轨迹
// false = 不启动 Viewer，用于真实性能测试
// ------------------------------------------------------------
static constexpr bool YZU_USE_VIEWER = true;

void LoadImages(
    const string &strAssociationFilename,
    vector<string> &vstrImageFilenamesRGB,
    vector<string> &vstrImageFilenamesD,
    vector<double> &vTimestamps
);

int main(int argc, char **argv)
{
    if(argc != 5)
    {
        cerr << endl
             << "Usage: ./rgbd_tum path_to_vocabulary path_to_settings path_to_sequence path_to_association"
             << endl;
        return 1;
    }

    // Retrieve paths to images
    vector<string> vstrImageFilenamesRGB;
    vector<string> vstrImageFilenamesD;
    vector<double> vTimestamps;

    string strAssociationFilename = string(argv[4]);

    LoadImages(
        strAssociationFilename,
        vstrImageFilenamesRGB,
        vstrImageFilenamesD,
        vTimestamps
    );

    // Check consistency in the number of images and depthmaps
    int nImages = static_cast<int>(vstrImageFilenamesRGB.size());

    if(vstrImageFilenamesRGB.empty())
    {
        cerr << endl << "No images found in provided path." << endl;
        return 1;
    }
    else if(vstrImageFilenamesD.size() != vstrImageFilenamesRGB.size())
    {
        cerr << endl << "Different number of images for rgb and depth." << endl;
        return 1;
    }

    cout << endl;
    cout << "[YZU] Viewer: " << (YZU_USE_VIEWER ? "ON" : "OFF") << endl;

    // Create SLAM system.
    // 最后一个参数控制是否启动 Viewer。
    ORB_SLAM3::System SLAM(
        argv[1],
        argv[2],
        ORB_SLAM3::System::RGBD,
        YZU_USE_VIEWER
    );

    float imageScale = SLAM.GetImageScale();

    // Vector for tracking time statistics
    vector<float> vTimesTrack;
    vTimesTrack.resize(nImages);

    cout << endl << "-------" << endl;
    cout << "Start processing sequence ..." << endl;
    cout << "Images in the sequence: " << nImages << endl << endl;

    // Main loop
    cv::Mat imRGB;
    cv::Mat imD;

    for(int ni = 0; ni < nImages; ni++)
    {
        // Read image and depthmap from file
        imRGB = cv::imread(
            string(argv[3]) + "/" + vstrImageFilenamesRGB[ni],
            cv::IMREAD_UNCHANGED
        );

        imD = cv::imread(
            string(argv[3]) + "/" + vstrImageFilenamesD[ni],
            cv::IMREAD_UNCHANGED
        );

        double tframe = vTimestamps[ni];

        if(imRGB.empty())
        {
            cerr << endl
                 << "Failed to load image at: "
                 << string(argv[3]) << "/" << vstrImageFilenamesRGB[ni]
                 << endl;
            return 1;
        }

        if(imD.empty())
        {
            cerr << endl
                 << "Failed to load depth image at: "
                 << string(argv[3]) << "/" << vstrImageFilenamesD[ni]
                 << endl;
            return 1;
        }

        if(imageScale != 1.f)
        {
            int width = static_cast<int>(imRGB.cols * imageScale);
            int height = static_cast<int>(imRGB.rows * imageScale);

            cv::resize(imRGB, imRGB, cv::Size(width, height));
            cv::resize(imD, imD, cv::Size(width, height));
        }

        std::chrono::steady_clock::time_point t1 =
            std::chrono::steady_clock::now();

        // Pass the image to the SLAM system
        SLAM.TrackRGBD(imRGB, imD, tframe);

        std::chrono::steady_clock::time_point t2 =
            std::chrono::steady_clock::now();

        double ttrack =
            std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();

        vTimesTrack[ni] = static_cast<float>(ttrack);

        // Wait to load the next frame
        double T = 0.0;

        if(ni < nImages - 1)
            T = vTimestamps[ni + 1] - tframe;
        else if(ni > 0)
            T = tframe - vTimestamps[ni - 1];

        if(ttrack < T)
            usleep(static_cast<useconds_t>((T - ttrack) * 1e6));
    }

    // Stop all threads
    SLAM.Shutdown();

    // Tracking time statistics
    sort(vTimesTrack.begin(), vTimesTrack.end());

    float totalTime = 0.0f;

    for(int ni = 0; ni < nImages; ni++)
    {
        totalTime += vTimesTrack[ni];
    }

    float meanTrackingTime = totalTime / static_cast<float>(nImages);
    float meanFPS = 1.0f / meanTrackingTime;

    cout << "-------" << endl << endl;
    cout << fixed << setprecision(6);
    cout << "median tracking time: " << vTimesTrack[nImages / 2] << endl;
    cout << "mean tracking time: " << meanTrackingTime << endl;
    cout << "mean FPS: " << meanFPS << endl;

    // Save camera trajectory
    SLAM.SaveTrajectoryTUM("CameraTrajectory.txt");
    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");

    return 0;
}

void LoadImages(
    const string &strAssociationFilename,
    vector<string> &vstrImageFilenamesRGB,
    vector<string> &vstrImageFilenamesD,
    vector<double> &vTimestamps
)
{
    ifstream fAssociation;
    fAssociation.open(strAssociationFilename.c_str());

    while(!fAssociation.eof())
    {
        string s;
        getline(fAssociation, s);

        if(!s.empty())
        {
            stringstream ss;
            ss << s;

            double t;
            string sRGB;
            string sD;

            ss >> t;
            vTimestamps.push_back(t);

            ss >> sRGB;
            vstrImageFilenamesRGB.push_back(sRGB);

            ss >> t;
            ss >> sD;
            vstrImageFilenamesD.push_back(sD);
        }
    }
}
