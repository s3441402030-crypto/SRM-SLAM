# Real-World Wheeled Mobile-Platform Experiments (SRM-SLAM)

This folder provides the estimated camera trajectories and representative test-site images corresponding to Section 4.7 (Figs. 14 and 15) of the manuscript:

> *Reliability-Aware RGB-D Camera Pose Estimation in Dynamic Scenes via Directional Information Constraints and Map Point Recovery*

## Directory Structure

- `trajectories/` — Camera pose trajectories in standard TUM RGB-D format (`timestamp tx ty tz qx qy qz qw`, units in meters):
  - `static_ORB_SLAM3.txt`: ORB-SLAM3 estimated camera trajectory on the pedestrian-free static closed-loop run.
  - `static_SRM_SLAM.txt`: SRM-SLAM estimated camera trajectory on the pedestrian-free static closed-loop run.
  - `dynamic_ORB_SLAM3.txt`: ORB-SLAM3 estimated camera trajectory on the pedestrian-disturbed closed-loop run.
  - `dynamic_SRM_SLAM.txt`: SRM-SLAM estimated camera trajectory on the pedestrian-disturbed closed-loop run.
- `scene_images/` — Representative venue and hardware setup images:
  - `test_hall_route_and_dynamic_regions.png`: Indoor test hall showing the clockwise rounded-rectangle closed-loop route and the two pedestrian-disturbed regions.
  - `mobile_platform_D435i.png`: Four-wheeled mobile acquisition platform and rigidly mounted Intel RealSense D435i RGB-D camera.

## Notes on Coordinate Frame and Evaluation Scope

1. **Camera coordinate frame**: In the initial camera frame, the *X*-axis points right, the *Y*-axis points downward, and the *Z*-axis points forward. Fig. 15 displays equal-scale horizontal *X*–*Z* projections trimmed at one complete closed loop.
2. **No external ground truth**: Neither the onboard IMU nor LiDAR participated in pose estimation or provided external ground truth; the indoor hall had no external motion-capture system. Accordingly, these trajectories support evaluation of horizontal closed-loop contour consistency, jump suppression, and distortion resistance rather than absolute metric localization error.
3. **Full RGB-D datasets (GitHub Releases)**: The full TUM-format RGB-D sequences are provided as release assets in this repository:
   - `static_data.zip`: Pedestrian-free static closed-loop RGB-D sequence (2,764 frames, 640×480 @ 30 Hz).
   - `dynamic_data.zip`: Pedestrian-disturbed closed-loop RGB-D sequence (3,433 frames, 640×480 @ 30 Hz; visible pedestrian heads/faces are mosaicked for privacy protection).
