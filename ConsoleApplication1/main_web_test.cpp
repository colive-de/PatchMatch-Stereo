//#include <iostream>
//#include <string>
//#include <opencv2/opencv.hpp>
//
//#include "web_api.h"
//
//using namespace std;
//using namespace cv;
//
//int main()
//{
//    // 1. 读取左右图像
//    Mat left = imread("B1.png", IMREAD_COLOR);
//    Mat right = imread("B2.png", IMREAD_COLOR);
//
//    if (left.empty() || right.empty())
//    {
//        cerr << "Failed to load B1.png or B2.png." << endl;
//        return -1;
//    }
//
//    if (left.rows != right.rows || left.cols != right.cols)
//    {
//        cerr << "Left and right images must have the same size." << endl;
//        return -1;
//    }
//
//    // 2. 配置网页接口参数
//    PatchMatchWebParameters params;
//
//    // 方案A：自动中心裁剪
//    params.useCenterCrop = true;
//    params.patchSize = 128;
//
//    params.useCenterCrop = false;
//    params.patchX = left.cols / 2 - 64;
//    params.patchY = left.rows / 2 - 64;
//    params.patchSize = 128;
//
//    params.minDisparity = 0;
//    params.maxDisparity = 60;
//    params.iterations = 3;
//
//    // 让接口内部自动按 maxDisparity / 2 推导 initialMaxDeltaZ
//    params.initialMaxDeltaZ = -1.0f;
//    params.initialMaxDeltaN = 1.0f;
//    params.refinementEndDeltaZ = 0.1f;
//    params.randomSeed = 12345u;
//
//    params.alpha = 0.9f;
//    params.tauColor = 10.0f;
//    params.tauGradient = 2.0f;
//    params.gamma = 10.0f;
//    params.windowRadius = 17;
//    params.outOfRangePenalty = 120.0f;
//
//    params.leftRightThreshold = 1;
//    params.medianWindowRadius = -1;   // 让接口内部使用 windowRadius
//    params.filterInvalidOnly = true;
//    params.runPostProcess = true;
//
//    // 3. 运行接口
//    PatchMatchWebResult result;
//    string errorMessage;
//
//    bool ok = runPatchMatchOnPatch(left, right, params, result, errorMessage);
//    if (!ok)
//    {
//        cerr << "runPatchMatchOnPatch failed: " << errorMessage << endl;
//        return -1;
//    }
//
//    // 4. 保存结果，便于检查
//    if (!result.leftPatchBgr.empty())
//    {
//        imwrite("web_left_patch.png", result.leftPatchBgr);
//    }
//
//    if (!result.rightPatchBgr.empty())
//    {
//        imwrite("web_right_patch.png", result.rightPatchBgr);
//    }
//
//    if (!result.leftGrayVis.empty())
//    {
//        imwrite("web_left_gray.png", result.leftGrayVis);
//    }
//
//    if (!result.rightGrayVis.empty())
//    {
//        imwrite("web_right_gray.png", result.rightGrayVis);
//    }
//
//    if (!result.leftGradXVis.empty())
//    {
//        imwrite("web_left_grad_x.png", result.leftGradXVis);
//    }
//
//    if (!result.leftGradYVis.empty())
//    {
//        imwrite("web_left_grad_y.png", result.leftGradYVis);
//    }
//
//    if (!result.rightGradXVis.empty())
//    {
//        imwrite("web_right_grad_x.png", result.rightGradXVis);
//    }
//
//    if (!result.rightGradYVis.empty())
//    {
//        imwrite("web_right_grad_y.png", result.rightGradYVis);
//    }
//
//    if (!result.leftDispRawVis.empty())
//    {
//        imwrite("web_left_disp_raw.png", result.leftDispRawVis);
//    }
//
//    if (!result.rightDispRawVis.empty())
//    {
//        imwrite("web_right_disp_raw.png", result.rightDispRawVis);
//    }
//
//    if (!result.leftDispFinalVis.empty())
//    {
//        imwrite("web_left_disp_final.png", result.leftDispFinalVis);
//    }
//
//    if (!result.rightDispFinalVis.empty())
//    {
//        imwrite("web_right_disp_final.png", result.rightDispFinalVis);
//    }
//
//    if (!result.leftValidityVis.empty())
//    {
//        imwrite("web_left_validity.png", result.leftValidityVis);
//    }
//
//    if (!result.rightValidityVis.empty())
//    {
//        imwrite("web_right_validity.png", result.rightValidityVis);
//    }
//
//    // 5. 输出日志
//    cout << "runPatchMatchOnPatch succeeded." << endl;
//    cout << "Used patch: x = " << result.usedPatchX
//        << ", y = " << result.usedPatchY
//        << ", size = " << result.usedPatchSize << endl;
//
//    cout << "Logs:" << endl;
//    for (size_t i = 0; i < result.logs.size(); ++i)
//    {
//        cout << "  [" << i + 1 << "] " << result.logs[i] << endl;
//    }
//
//    return 0;
//}