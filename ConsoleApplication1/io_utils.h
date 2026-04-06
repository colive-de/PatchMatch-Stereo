#pragma once
#ifndef IO_UTILS_H
#define IO_UTILS_H

#include <iostream>
#include <string>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// 读取单张图像
bool loadImage(const string& path, Mat& image, int flags = IMREAD_COLOR);

// 读取左右图像并检查
bool loadStereoImages(const string& leftPath, const string& rightPath, Mat& left, Mat& right);

// 检查图像是否为空
bool checkImage(const Mat& img, const string& name);

// 检查左右图尺寸是否一致
bool checkSameSize(const Mat& left, const Mat& right);

// 保存左右拼接图
bool savePairImage(const Mat& left, const Mat& right, const string& savePath);

// 计算灰度图、x方向梯度、y方向梯度
void computeGrayAndGradient(const Mat& color, Mat& gray, Mat& gradX, Mat& gradY);

// 保存灰度图
bool saveGrayImage(const Mat& gray, const string& savePath);

// 保存浮点图可视化结果（自动归一化到 0~255）
bool saveFloatVisualization(const Mat& src, const string& savePath);

// 保存梯度图可视化结果
bool saveGradientVisualization(const Mat& grad, const string& savePath);

void convertColorToFloat32(const Mat& src, Mat& dst);

#endif