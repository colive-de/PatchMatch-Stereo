#pragma once
#ifndef PLANE_H
#define PLANE_H

#include <iostream>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

class Plane
{
public:
    Plane();
    Plane(float a, float b, float c);
    Plane(const Vec3f& point, const Vec3f& normal);

    // 从“系数”推导“法向量”
    void setCoefficients(float a, float b, float c);

    // 从“点法式”推导“系数”
    void setFromPointNormal(const Vec3f& point, const Vec3f& normal);

    float getA() const;
    float getB() const;
    float getC() const;

    Vec3f getPoint() const;
    Vec3f getNormal() const;
    Vec3f getCoefficients() const;

    // 计算视差, 直接带入公式求 z, 返回 ax + by + c。
    float disparityAt(float x, float y) const;

    // 合法性检查 ---检查系数、法向量、点是否是有限数
    bool isValid() const;

    Plane viewTransform(int x, int y, int sign, int& qx, int& qy) const;

private:
	Vec3f point_;  // 平面上的一个点 (x, y, z)
	Vec3f normal_; // 平面的法向量 (nx, ny, nz)
	Vec3f coeff_;  // 平面的系数 (a, b, c)，满足 z = ax + by + c
};

#endif