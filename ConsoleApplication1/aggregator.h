#pragma once
#ifndef AGGREGATOR_H
#define AGGREGATOR_H

#include <iostream>
#include <opencv2/opencv.hpp>
#include "plane.h"
#include "cost.h"

using namespace std;
using namespace cv;

struct AggregationParameters
{
    int minDisparity;
    int maxDisparity;
    int windowRadius;
    float outOfRangePenalty;

    AggregationParameters();
};

// 判断整数像素是否在图像范围内
bool isInsideImage(const Mat& image, int x, int y);

// 计算给定像素在给定平面下的视差
float computePlaneDisparityAtPixel(const Plane& plane, int x, int y);

// 根据参考视图方向，计算匹配点横坐标
// referenceView = 0 表示左图为参考，此时 xr = x - d
// referenceView = 1 表示右图为参考，此时 xl = x + d
float computeMatchedX(int x, float disparity, int referenceView);

// 计算单个支持像素 q 对总代价的贡献：w(p,q) * rho(q,q')
float computeWeightedContribution(
    const Mat& refColor,
    const Mat& tgtColor,
    const Mat& refGradX,
    const Mat& refGradY,
    const Mat& tgtGradX,
    const Mat& tgtGradY,
    int centerX, int centerY,
    int qx, int qy,
    float matchedX,
    const CostParameters& costParams);

// 计算聚合代价 m(p, f)
float computeAggregatedCost(
    const Mat& refColor,
    const Mat& tgtColor,
    const Mat& refGradX,
    const Mat& refGradY,
    const Mat& tgtGradX,
    const Mat& tgtGradY,
    int centerX, int centerY,
    const Plane& plane,
    int referenceView,
    const CostParameters& costParams,
    const AggregationParameters& aggParams,
    float earlyStopCost = FLT_MAX);

#endif