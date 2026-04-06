#pragma once
#ifndef POSTPROCESS_H
#define POSTPROCESS_H

#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <opencv2/opencv.hpp>
#include "cost.h"

using namespace std;
using namespace cv;

struct PostProcessParameters
{
    int leftRightThreshold;   // 左右一致性阈值
    int medianWindowRadius;   // 加权中值滤波窗口半径
    bool filterInvalidOnly;   // 是否只对无效点做滤波

    PostProcessParameters();
};

class PostProcessor
{
public:
    PostProcessor();
    PostProcessor(const CostParameters& costParams,
        const PostProcessParameters& postParams);

    void setParameters(const CostParameters& costParams,
        const PostProcessParameters& postParams);

    bool process(const Mat& leftColor32,
        const Mat& rightColor32,
        const Mat& leftDispRaw,
        const Mat& rightDispRaw,
        Mat& leftDispFinal,
        Mat& rightDispFinal,
        Mat& leftValidityMask,
        Mat& rightValidityMask);

private:
    bool validateInputs(const Mat& leftColor32,
        const Mat& rightColor32,
        const Mat& leftDispRaw,
        const Mat& rightDispRaw) const;

    void leftRightConsistencyCheck(const Mat& leftDisp,
        const Mat& rightDisp,
        Mat& leftValidity,
        Mat& rightValidity) const;

    void fillInvalidPixels(const Mat& disparity,
        const Mat& validityMask,
        Mat& filledDisparity) const;

    float fillOneInvalidPixel(const Mat& disparity,
        const Mat& validityMask,
        int x, int y) const;

    void weightedMedianFilter(const Mat& color32,
        const Mat& inputDisparity,
        const Mat& validityMask,
        Mat& outputDisparity) const;

    float computeWeightedMedianAtPixel(const Mat& color32,
        const Mat& disparity,
        const Mat& validityMask,
        int cx, int cy) const;

private:
    CostParameters costParams_;
    PostProcessParameters postParams_;
};

#endif