#include <iostream>
#include <string>
#include <opencv2/opencv.hpp>

#include "io_utils.h"
#include "plane.h"
#include "cost.h"
#include "aggregator.h"
#include "patchmatch.h"
#include "postprocess.h"

using namespace std;
using namespace cv;

int main()
{
    // =========================
    // 1. 输入路径
    // =========================
    string leftPath = "B1.png";
    string rightPath = "B2.png";

    // =========================
    // 2. 读取左右图像
    // =========================
    Mat leftImage, rightImage;

    if (!loadStereoImages(leftPath, rightPath, leftImage, rightImage))
    {
        cerr << "Failed to load stereo image pair." << endl;
        return -1;
    }

    cout << "Stereo images loaded successfully." << endl;
    cout << "Image size: " << leftImage.cols << " x " << leftImage.rows << endl;

    // =========================
    // 3. 保存左右拼接图
    // =========================
    if (!savePairImage(leftImage, rightImage, "pair.png"))
    {
        cerr << "Failed to save pair image." << endl;
        return -1;
    }

    // =========================
    // 4. 计算灰度图与梯度图
    // =========================
    Mat leftGray, rightGray;
    Mat leftGradX, leftGradY;
    Mat rightGradX, rightGradY;

    computeGrayAndGradient(leftImage, leftGray, leftGradX, leftGradY);
    computeGrayAndGradient(rightImage, rightGray, rightGradX, rightGradY);

    if (leftGray.empty() || rightGray.empty() ||
        leftGradX.empty() || leftGradY.empty() ||
        rightGradX.empty() || rightGradY.empty())
    {
        cerr << "Failed to compute grayscale or gradient images." << endl;
        return -1;
    }

    cout << "Grayscale and gradient images computed successfully." << endl;

    // =========================
    // 5. 保存灰度图
    // =========================
    if (!saveGrayImage(leftGray, "left_gray.png"))
    {
        cerr << "Failed to save left_gray.png" << endl;
        return -1;
    }

    if (!saveGrayImage(rightGray, "right_gray.png"))
    {
        cerr << "Failed to save right_gray.png" << endl;
        return -1;
    }

    // =========================
    // 6. 保存梯度可视化结果
    // =========================
    if (!saveGradientVisualization(leftGradX, "left_grad_x.png"))
    {
        cerr << "Failed to save left_grad_x.png" << endl;
        return -1;
    }

    if (!saveGradientVisualization(leftGradY, "left_grad_y.png"))
    {
        cerr << "Failed to save left_grad_y.png" << endl;
        return -1;
    }

    if (!saveGradientVisualization(rightGradX, "right_grad_x.png"))
    {
        cerr << "Failed to save right_grad_x.png" << endl;
        return -1;
    }

    if (!saveGradientVisualization(rightGradY, "right_grad_y.png"))
    {
        cerr << "Failed to save right_grad_y.png" << endl;
        return -1;
    }

    // =========================
    // 7. 构造 float 三通道颜色图
    // =========================
    Mat leftColor32, rightColor32;
    convertColorToFloat32(leftImage, leftColor32);
    convertColorToFloat32(rightImage, rightColor32);

    if (leftColor32.empty() || rightColor32.empty())
    {
        cerr << "Failed to convert color images to CV_32FC3." << endl;
        return -1;
    }

    cout << "Color images converted to CV_32FC3 successfully." << endl;

    // =========================
    // 8. Plane 基本测试
    // =========================
    Plane testPlane(Vec3f(100.0f, 50.0f, 10.0f), Vec3f(0.0f, 0.0f, 1.0f));

    cout << "Test plane coefficients: "
        << testPlane.getA() << ", "
        << testPlane.getB() << ", "
        << testPlane.getC() << endl;

    cout << "Test plane disparity at (100, 50): "
        << testPlane.disparityAt(100.0f, 50.0f) << endl;

    // =========================
    // 9. cost 模块测试
    // =========================
    CostParameters costParams;

    int testX = leftImage.cols / 2;
    int testY = leftImage.rows / 2;
    float testDisparity = 5.25f;
    float matchedX = static_cast<float>(testX) - testDisparity;

    float matchingCost = computeMatchingCost(
        leftColor32, rightColor32,
        leftGradX, leftGradY,
        rightGradX, rightGradY,
        testX, testY,
        matchedX, testY,
        costParams
    );

    float supportWeight = computeSupportWeight(
        leftColor32,
        testX, testY,
        min(testX + 1, leftImage.cols - 1), testY,
        costParams.gamma
    );

    cout << "Matching cost at center pixel: " << matchingCost << endl;
    cout << "Support weight between neighboring pixels: " << supportWeight << endl;

    // =========================
    // 10. aggregator 模块测试
    // =========================
    AggregationParameters aggParams;

    float aggregatedCost = computeAggregatedCost(
        leftColor32, rightColor32,
        leftGradX, leftGradY,
        rightGradX, rightGradY,
        testX, testY,
        testPlane,
        0,
        costParams,
        aggParams
    );

    cout << "Aggregated cost at center pixel: " << aggregatedCost << endl;

    // =========================
    // 11. PatchMatch 参数配置
    // =========================
    PatchMatchParameters patchMatchParams;
    patchMatchParams.iterations = 3;
    patchMatchParams.minDisparity = 0;
    patchMatchParams.maxDisparity = 60;
    patchMatchParams.initialMaxDeltaZ = patchMatchParams.maxDisparity / 2.0f;
    patchMatchParams.initialMaxDeltaN = 1.0f;
    patchMatchParams.refinementEndDeltaZ = 0.1f;
    patchMatchParams.randomSeed = 12345u;

    PatchMatchStereo patchMatch(costParams, aggParams, patchMatchParams);

    // =========================
    // 12. 设置 PatchMatch 输入
    // =========================
    if (!patchMatch.setInput(
        leftColor32, rightColor32,
        leftGradX, leftGradY,
        rightGradX, rightGradY))
    {
        cerr << "Failed to set PatchMatch input." << endl;
        return -1;
    }

    cout << "PatchMatch input set successfully." << endl;

    // =========================
    // 13. 运行 PatchMatch
    // =========================
    if (!patchMatch.run())
    {
        cerr << "PatchMatch run failed." << endl;
        return -1;
    }

    cout << "PatchMatch finished successfully." << endl;

    // =========================
    // 14. 获取原始视差图
    // =========================
    Mat leftDispRaw = patchMatch.getLeftDisparityMap();
    Mat rightDispRaw = patchMatch.getRightDisparityMap();

    if (leftDispRaw.empty() || rightDispRaw.empty())
    {
        cerr << "Failed to get raw disparity maps." << endl;
        return -1;
    }

    // =========================
    // 15. 保存原始视差图可视化
    // =========================
    if (!saveFloatVisualization(leftDispRaw, "left_disp_raw.png"))
    {
        cerr << "Failed to save left_disp_raw.png" << endl;
        return -1;
    }

    if (!saveFloatVisualization(rightDispRaw, "right_disp_raw.png"))
    {
        cerr << "Failed to save right_disp_raw.png" << endl;
        return -1;
    }

    cout << endl;
    cout << "========================================" << endl;
    cout << "PatchMatch Stereo current stage finished successfully." << endl;
    cout << "Generated files:" << endl;
    cout << "1. pair.png" << endl;
    cout << "2. left_gray.png" << endl;
    cout << "3. right_gray.png" << endl;
    cout << "4. left_grad_x.png" << endl;
    cout << "5. left_grad_y.png" << endl;
    cout << "6. right_grad_x.png" << endl;
    cout << "7. right_grad_y.png" << endl;
    cout << "8. left_disp_raw.png" << endl;
    cout << "9. right_disp_raw.png" << endl;
    cout << "========================================" << endl;

    PostProcessParameters postParams;
    postParams.leftRightThreshold = 1;
    postParams.medianWindowRadius = costParams.windowRadius;
    postParams.filterInvalidOnly = true;

    PostProcessor postProcessor(costParams, postParams);

    Mat leftDispFinal, rightDispFinal;
    Mat leftValidityMask, rightValidityMask;

    if (!postProcessor.process(
        leftColor32, rightColor32,
        leftDispRaw, rightDispRaw,
        leftDispFinal, rightDispFinal,
        leftValidityMask, rightValidityMask))
    {
        cerr << "Post-processing failed." << endl;
        return -1;
    }

    if (!saveFloatVisualization(leftDispFinal, "left_disp_final.png"))
    {
        cerr << "Failed to save left_disp_final.png" << endl;
        return -1;
    }

    if (!saveFloatVisualization(rightDispFinal, "right_disp_final.png"))
    {
        cerr << "Failed to save right_disp_final.png" << endl;
        return -1;
    }

    if (!imwrite("left_validity.png", leftValidityMask))
    {
        cerr << "Failed to save left_validity.png" << endl;
        return -1;
    }

    if (!imwrite("right_validity.png", rightValidityMask))
    {
        cerr << "Failed to save right_validity.png" << endl;
        return -1;
    }

    cout << "Post-processing finished successfully." << endl;

    return 0;
}