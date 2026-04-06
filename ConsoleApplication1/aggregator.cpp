#include "aggregator.h"

AggregationParameters::AggregationParameters()
{
    minDisparity = 0;
    maxDisparity = 60;
    windowRadius = 17;          // 35x35
    outOfRangePenalty = 120.0f; // 参考原始实现里的 plane penalty
}

bool isInsideImage(const Mat& image, int x, int y)
{
    if (image.empty())
    {
        return false;
    }

    return (x >= 0 && x < image.cols && y >= 0 && y < image.rows);
}

float computePlaneDisparityAtPixel(const Plane& plane, int x, int y)
{
    return plane.disparityAt(static_cast<float>(x), static_cast<float>(y));
}

float computeMatchedX(int x, float disparity, int referenceView)
{
    if (referenceView == 0)
    {
        return static_cast<float>(x) - disparity;
    }
    else
    {
        return static_cast<float>(x) + disparity;
    }
}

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
    const CostParameters& costParams)
{
    float weight = computeSupportWeight(refColor, centerX, centerY, qx, qy, costParams.gamma);

    float matchingCost = computeMatchingCost(
        refColor, tgtColor,
        refGradX, refGradY,
        tgtGradX, tgtGradY,
        qx, qy,
        matchedX, qy,
        costParams
    );

    return weight * matchingCost;
}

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
    float earlyStopCost)
{
    if (refColor.empty() || tgtColor.empty() ||
        refGradX.empty() || refGradY.empty() ||
        tgtGradX.empty() || tgtGradY.empty())
    {
        return FLT_MAX;
    }

    if (!isInsideImage(refColor, centerX, centerY))
    {
        return FLT_MAX;
    }

    if (!plane.isValid())
    {
        return FLT_MAX;
    }

    float totalCost = 0.0f;
    int half = aggParams.windowRadius;

    for (int qy = centerY - half; qy <= centerY + half; ++qy)
    {
        for (int qx = centerX - half; qx <= centerX + half; ++qx)
        {
            if (!isInsideImage(refColor, qx, qy))
            {
                continue;
            }

            float disparity = computePlaneDisparityAtPixel(plane, qx, qy);

            if (disparity < static_cast<float>(aggParams.minDisparity) ||
                disparity > static_cast<float>(aggParams.maxDisparity))
            {
                totalCost += aggParams.outOfRangePenalty;
                if (totalCost >= earlyStopCost)
                {
                    return totalCost;
                }
                continue;
            }

            float matchedX = computeMatchedX(qx, disparity, referenceView);

            if (!isInsideForInterpolation(tgtColor, matchedX, static_cast<float>(qy)) ||
                !isInsideForInterpolation(tgtGradX, matchedX, static_cast<float>(qy)) ||
                !isInsideForInterpolation(tgtGradY, matchedX, static_cast<float>(qy)))
            {
                totalCost += aggParams.outOfRangePenalty;
                if (totalCost >= earlyStopCost)
                {
                    return totalCost;
                }
                continue;
            }

            totalCost += computeWeightedContribution(
                refColor, tgtColor,
                refGradX, refGradY,
                tgtGradX, tgtGradY,
                centerX, centerY,
                qx, qy,
                matchedX,
                costParams
            );

            if (totalCost >= earlyStopCost)
            {
                return totalCost;
            }
        }
    }

    return totalCost;
}