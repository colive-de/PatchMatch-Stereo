#pragma once
#ifndef COST_H
#define COST_H

#include <iostream>
#include <cmath>
#include <algorithm>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

struct CostParameters
{
    float alpha;          // 颜色项与梯度项平衡参数
    float tauColor;       // 颜色代价截断阈值
    float tauGradient;    // 梯度代价截断阈值
    float gamma;          // 支持权重参数
    int windowRadius;     // 支持窗口半径，后续 aggregator 会用到

    CostParameters();
};

// 判断连续坐标是否可用于双线性插值
bool isInsideForInterpolation(const Mat& image, float x, float y);

// 双线性插值：单通道 float 图像
float bilinearInterpolateGray(const Mat& image, float x, float y);

// 双线性插值：三通道 float 彩色图像（BGR）
Vec3f bilinearInterpolateColor(const Mat& image, float x, float y);

// 根据 gx, gy 计算梯度幅值
float getGradientMagnitude(float gx, float gy);

// 在连续位置处通过 gradX / gradY 双线性插值得到梯度幅值
float bilinearInterpolateGradientMagnitude(const Mat& gradX, const Mat& gradY, float x, float y);

// 三通道颜色 L1 距离
float colorL1Distance(const Vec3f& c1, const Vec3f& c2);

// 计算颜色代价
float computeColorCost(const Mat& leftColor,
    const Mat& rightColor,
    int xLeft, int yLeft,
    float xRight, int yRight,
    float tauColor);

// 计算梯度代价
float computeGradientCost(const Mat& leftGradX,
    const Mat& leftGradY,
    const Mat& rightGradX,
    const Mat& rightGradY,
    int xLeft, int yLeft,
    float xRight, int yRight,
    float tauGradient);

// 计算论文公式(5)中的 rho(q, q')
float computeMatchingCost(const Mat& leftColor,
    const Mat& rightColor,
    const Mat& leftGradX,
    const Mat& leftGradY,
    const Mat& rightGradX,
    const Mat& rightGradY,
    int xLeft, int yLeft,
    float xRight, int yRight,
    const CostParameters& params);

// 计算论文公式(4)中的 w(p, q)
float computeSupportWeight(const Mat& image,
    int px, int py,
    int qx, int qy,
    float gamma);

#endif