#pragma once

namespace ORB_SLAM3
{

struct EdgeDRConfig
{
    static constexpr bool ENABLE_EDGE_DR_SLAM = true;

    static constexpr bool ENABLE_YOLO_DETECT = true;
    static constexpr bool ENABLE_YOLO_ASYNC = true;
    static constexpr bool ENABLE_YOLO_TENSORRT_FP16 = true;
    static constexpr bool ENABLE_PERSON_ONLY = true;

    static constexpr int YOLO_INPUT_SIZE = 640;
    static constexpr int YOLO_PERSON_CLASS_ID = 0;
    static constexpr int YOLO_CLASS_NUM = 80;
    static constexpr float YOLO_CONF_THRESH = 0.35f;
    static constexpr float YOLO_NMS_THRESH = 0.45f;
    static constexpr const char* YOLO_ONNX_MODEL_PATH = "yolov8n.onnx";
    static constexpr const char* YOLO_TRT_CACHE_PATH = "trt_cache";

    static constexpr bool ENABLE_SEMANTIC_TIMESTAMP_ALIGN = true;
    static constexpr bool ENABLE_FORWARD_BOX_PREDICTION = true;
    static constexpr bool ENABLE_BOX_ADAPTIVE_EXPANSION = true;
    static constexpr float SEMANTIC_TTL_SEC = 0.50f;
    static constexpr float BASE_BOX_EXPAND_RATIO = 0.08f;
    static constexpr float MAX_BOX_EXPAND_RATIO = 0.25f;

    static constexpr float DEFAULT_DEPTH_FACTOR = 1000.0f;
    static constexpr float MIN_VALID_DEPTH_M = 0.10f;
    static constexpr float MAX_VALID_DEPTH_M = 8.00f;

    static constexpr bool ENABLE_DEPTH_LAYER_RELIABILITY = true;
    static constexpr bool ENABLE_BACKGROUND_CONNECTIVITY = true;
    static constexpr bool ENABLE_BOUNDARY_SOFT_WEIGHT = true;
    static constexpr bool ENABLE_INVALID_DEPTH_SOFT_WEIGHT = true;

    static constexpr float ROI_EXPAND_RATIO = 0.15f;
    static constexpr int DEPTH_GRID_DOWNSAMPLE = 4;
    static constexpr float DEPTH_CONN_THRESH_M = 0.08f;
    static constexpr float DEPTH_DISCONTINUITY_THRESH_M = 0.12f;
    static constexpr float BOX_BOUNDARY_RATIO = 0.08f;

    static constexpr bool ENABLE_TRACKING_WEIGHTED_POSE = true;
    static constexpr bool ENABLE_HARD_DELETE_DYNAMIC = false;

    static constexpr float WEIGHT_STATIC = 1.0f;
    static constexpr float WEIGHT_DYNAMIC = 0.01f;
    static constexpr float WEIGHT_UNCERTAIN = 0.30f;
    static constexpr float WEIGHT_INVALID_DEPTH = 0.20f;
    static constexpr float WEIGHT_OUTSIDE_BOX = 1.0f;

    static constexpr float RELIABLE_INLIER_WEIGHT_THRESH = 0.50f;

    static constexpr bool ENABLE_EDGE_DR_LOG = true;
    static constexpr bool ENABLE_TIME_PROFILING = true;
    static constexpr int LOG_FLUSH_INTERVAL = 30;
};

} // namespace ORB_SLAM3
