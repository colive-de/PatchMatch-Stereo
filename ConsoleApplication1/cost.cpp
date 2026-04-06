#include "cost.h"

CostParameters::CostParameters()
{
    alpha = 0.9f;
    tauColor = 10.0f;
    tauGradient = 2.0f;
    gamma = 10.0f;
    windowRadius = 17;    // 35x35 窗口
}

// 判断连续坐标是否可用于双线性插值
bool isInsideForInterpolation(const Mat& image, float x, float y)
{
    if (image.empty())
    {
        return false;
    }

    if (image.cols < 2 || image.rows < 2)
    {
        return false;
    }

    if (x < 0.0f || y < 0.0f)
    {
        return false;
    }

    if (x >= static_cast<float>(image.cols - 1) ||
        y >= static_cast<float>(image.rows - 1))
    {
        return false;
    }

    return true;
}


// 双线性插值：单通道 float 图像
float bilinearInterpolateGray(const Mat& image, float x, float y)
{
    if (image.empty())
    {
        return 0.0f;
    }

    if (image.type() != CV_32F)
    {
        return 0.0f;
    }

    if (!isInsideForInterpolation(image, x, y))
    {
        return 0.0f;
    }

    int x0 = static_cast<int>(floor(x));
    int y0 = static_cast<int>(floor(y));
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float dx = x - static_cast<float>(x0);
    float dy = y - static_cast<float>(y0);

    float v00 = image.at<float>(y0, x0);
    float v01 = image.at<float>(y0, x1);
    float v10 = image.at<float>(y1, x0);
    float v11 = image.at<float>(y1, x1);

    float v0 = v00 * (1.0f - dx) + v01 * dx;
    float v1 = v10 * (1.0f - dx) + v11 * dx;

    return v0 * (1.0f - dy) + v1 * dy;
}


// 双线性插值：三通道 float 图像
Vec3f bilinearInterpolateColor(const Mat& image, float x, float y)
{
    if (image.empty())
    {
        return Vec3f(0.0f, 0.0f, 0.0f);
    }

    if (image.type() != CV_32FC3)
    {
        return Vec3f(0.0f, 0.0f, 0.0f);
    }

    if (!isInsideForInterpolation(image, x, y))
    {
        return Vec3f(0.0f, 0.0f, 0.0f);
    }

    int x0 = static_cast<int>(floor(x));
    int y0 = static_cast<int>(floor(y));
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float dx = x - static_cast<float>(x0);
    float dy = y - static_cast<float>(y0);

    Vec3f v00 = image.at<Vec3f>(y0, x0);
    Vec3f v01 = image.at<Vec3f>(y0, x1);
    Vec3f v10 = image.at<Vec3f>(y1, x0);
    Vec3f v11 = image.at<Vec3f>(y1, x1);

    Vec3f v0 = v00 * (1.0f - dx) + v01 * dx;
    Vec3f v1 = v10 * (1.0f - dx) + v11 * dx;

    return v0 * (1.0f - dy) + v1 * dy;
}

// 根据 gx, gy 计算梯度幅值
float getGradientMagnitude(float gx, float gy)
{
    return sqrt(gx * gx + gy * gy);
}


// 在连续位置处通过 gradX 与 gradY 双线性插值得到梯度幅值
float bilinearInterpolateGradientMagnitude(const Mat& gradX, const Mat& gradY, float x, float y)
{
    if (gradX.empty() || gradY.empty())
    {
        return 0.0f;
    }

    if (gradX.type() != CV_32F || gradY.type() != CV_32F)
    {
        return 0.0f;
    }

    if (!isInsideForInterpolation(gradX, x, y) || !isInsideForInterpolation(gradY, x, y))
    {
        return 0.0f;
    }

    float gx = bilinearInterpolateGray(gradX, x, y);
    float gy = bilinearInterpolateGray(gradY, x, y);

    return getGradientMagnitude(gx, gy);
}

// 三通道颜色 L1 距离
float colorL1Distance(const Vec3f& c1, const Vec3f& c2)
{
    return fabs(c1[0] - c2[0]) +
        fabs(c1[1] - c2[1]) +
        fabs(c1[2] - c2[2]);
}

// 计算颜色代价
float computeColorCost(const Mat& leftColor,
    const Mat& rightColor,
    int xLeft, int yLeft,
    float xRight, int yRight,
    float tauColor)
{
    if (leftColor.empty() || rightColor.empty())
    {
        return tauColor;
    }

    if (leftColor.type() != CV_32FC3 || rightColor.type() != CV_32FC3)
    {
        return tauColor;
    }

    if (xLeft < 0 || xLeft >= leftColor.cols ||
        yLeft < 0 || yLeft >= leftColor.rows)
    {
        return tauColor;
    }

    if (yRight < 0 || yRight >= rightColor.rows)
    {
        return tauColor;
    }

    if (!isInsideForInterpolation(rightColor, xRight, static_cast<float>(yRight)))
    {
        return tauColor;
    }

    Vec3f cLeft = leftColor.at<Vec3f>(yLeft, xLeft);
    Vec3f cRight = bilinearInterpolateColor(rightColor, xRight, static_cast<float>(yRight));

    float dist = colorL1Distance(cLeft, cRight);

    return min(dist, tauColor);
}


// 计算梯度代价
float computeGradientCost(const Mat& leftGradX,
    const Mat& leftGradY,
    const Mat& rightGradX,
    const Mat& rightGradY,
    int xLeft, int yLeft,
    float xRight, int yRight,
    float tauGradient)
{
    if (leftGradX.empty() || leftGradY.empty() ||
        rightGradX.empty() || rightGradY.empty())
    {
        return tauGradient;
    }

    if (leftGradX.type() != CV_32F || leftGradY.type() != CV_32F ||
        rightGradX.type() != CV_32F || rightGradY.type() != CV_32F)
    {
        return tauGradient;
    }

    if (xLeft < 0 || xLeft >= leftGradX.cols ||
        yLeft < 0 || yLeft >= leftGradX.rows)
    {
        return tauGradient;
    }

    if (yRight < 0 || yRight >= rightGradX.rows)
    {
        return tauGradient;
    }

    if (!isInsideForInterpolation(rightGradX, xRight, static_cast<float>(yRight)) ||
        !isInsideForInterpolation(rightGradY, xRight, static_cast<float>(yRight)))
    {
        return tauGradient;
    }

    float gxLeft = leftGradX.at<float>(yLeft, xLeft);
    float gyLeft = leftGradY.at<float>(yLeft, xLeft);
    float gradLeft = getGradientMagnitude(gxLeft, gyLeft);

    float gradRight = bilinearInterpolateGradientMagnitude(rightGradX, rightGradY,
        xRight, static_cast<float>(yRight));

    float dist = fabs(gradLeft - gradRight);

    return min(dist, tauGradient);
}


// 计算论文公式(5)中的 rho(q, q')
float computeMatchingCost(const Mat& leftColor,
    const Mat& rightColor,
    const Mat& leftGradX,
    const Mat& leftGradY,
    const Mat& rightGradX,
    const Mat& rightGradY,
    int xLeft, int yLeft,
    float xRight, int yRight,
    const CostParameters& params)
{
    float colorCost = computeColorCost(leftColor, rightColor,
        xLeft, yLeft,
        xRight, yRight,
        params.tauColor);

    float gradientCost = computeGradientCost(leftGradX, leftGradY,
        rightGradX, rightGradY,
        xLeft, yLeft,
        xRight, yRight,
        params.tauGradient);

    return (1.0f - params.alpha) * colorCost + params.alpha * gradientCost;
}


// 计算支持权重
float computeSupportWeight(const Mat& image,
    int px, int py,
    int qx, int qy,
    float gamma)
{
    if (image.empty())
    {
        return 0.0f;
    }

    if (image.type() != CV_32FC3)
    {
        return 0.0f;
    }

    if (gamma <= 0.0f)
    {
        return 0.0f;
    }

    if (px < 0 || px >= image.cols || py < 0 || py >= image.rows)
    {
        return 0.0f;
    }

    if (qx < 0 || qx >= image.cols || qy < 0 || qy >= image.rows)
    {
        return 0.0f;
    }

    Vec3f cp = image.at<Vec3f>(py, px);
    Vec3f cq = image.at<Vec3f>(qy, qx);

    float colorDist = colorL1Distance(cp, cq);

    return exp(-colorDist / gamma);
}