#include "postprocess.h"
#include <cfloat>

#ifdef _OPENMP
#include <omp.h>
#endif

PostProcessParameters::PostProcessParameters()
{
    leftRightThreshold = 1;
    medianWindowRadius = 17;   // 默认跟匹配窗口一致，可按需调整
    filterInvalidOnly = true;  // 只对无效点滤波，更快也更符合论文语义
}

PostProcessor::PostProcessor()
{
}

PostProcessor::PostProcessor(const CostParameters& costParams,
    const PostProcessParameters& postParams)
{
    setParameters(costParams, postParams);
}

void PostProcessor::setParameters(const CostParameters& costParams,
    const PostProcessParameters& postParams)
{
    costParams_ = costParams;
    postParams_ = postParams;
}

bool PostProcessor::process(const Mat& leftColor32,
    const Mat& rightColor32,
    const Mat& leftDispRaw,
    const Mat& rightDispRaw,
    Mat& leftDispFinal,
    Mat& rightDispFinal,
    Mat& leftValidityMask,
    Mat& rightValidityMask)
{
    if (!validateInputs(leftColor32, rightColor32, leftDispRaw, rightDispRaw))
    {
        cerr << "PostProcessor::process failed because input validation failed." << endl;
        return false;
    }

    cout << "[PostProcess] Left-right consistency check..." << endl;
    leftRightConsistencyCheck(leftDispRaw, rightDispRaw, leftValidityMask, rightValidityMask);

    Mat leftFilled, rightFilled;

    cout << "[PostProcess] Filling invalid pixels..." << endl;
    fillInvalidPixels(leftDispRaw, leftValidityMask, leftFilled);
    fillInvalidPixels(rightDispRaw, rightValidityMask, rightFilled);

    cout << "[PostProcess] Weighted median filtering..." << endl;
    weightedMedianFilter(leftColor32, leftFilled, leftValidityMask, leftDispFinal);
    weightedMedianFilter(rightColor32, rightFilled, rightValidityMask, rightDispFinal);

    cout << "[PostProcess] Finished." << endl;
    return true;
}

bool PostProcessor::validateInputs(const Mat& leftColor32,
    const Mat& rightColor32,
    const Mat& leftDispRaw,
    const Mat& rightDispRaw) const
{
    if (leftColor32.empty() || rightColor32.empty() ||
        leftDispRaw.empty() || rightDispRaw.empty())
    {
        return false;
    }

    if (leftColor32.type() != CV_32FC3 || rightColor32.type() != CV_32FC3)
    {
        cerr << "PostProcessor expects CV_32FC3 color images." << endl;
        return false;
    }

    if (leftDispRaw.type() != CV_32F || rightDispRaw.type() != CV_32F)
    {
        cerr << "PostProcessor expects CV_32F disparity maps." << endl;
        return false;
    }

    if (leftColor32.rows != rightColor32.rows || leftColor32.cols != rightColor32.cols)
    {
        return false;
    }

    if (leftDispRaw.rows != rightDispRaw.rows || leftDispRaw.cols != rightDispRaw.cols)
    {
        return false;
    }

    if (leftColor32.rows != leftDispRaw.rows || leftColor32.cols != leftDispRaw.cols)
    {
        return false;
    }

    return true;
}

void PostProcessor::leftRightConsistencyCheck(const Mat& leftDisp,
    const Mat& rightDisp,
    Mat& leftValidity,
    Mat& rightValidity) const
{
    int rows = leftDisp.rows;
    int cols = leftDisp.cols;

    leftValidity = Mat(rows, cols, CV_8U, Scalar(0));
    rightValidity = Mat(rows, cols, CV_8U, Scalar(0));

#pragma omp parallel for schedule(static)
    for (int y = 0; y < rows; ++y)
    {
        for (int x = 0; x < cols; ++x)
        {
            float dLeft = leftDisp.at<float>(y, x);
            int xr = cvRound(static_cast<float>(x) - dLeft);

            if (xr >= 0 && xr < cols)
            {
                float dRight = rightDisp.at<float>(y, xr);
                if (fabs(dLeft - dRight) <= static_cast<float>(postParams_.leftRightThreshold))
                {
                    leftValidity.at<uchar>(y, x) = 255;
                }
            }

            float dRightSelf = rightDisp.at<float>(y, x);
            int xl = cvRound(static_cast<float>(x) + dRightSelf);

            if (xl >= 0 && xl < cols)
            {
                float dLeftMatch = leftDisp.at<float>(y, xl);
                if (fabs(dRightSelf - dLeftMatch) <= static_cast<float>(postParams_.leftRightThreshold))
                {
                    rightValidity.at<uchar>(y, x) = 255;
                }
            }
        }
    }
}

void PostProcessor::fillInvalidPixels(const Mat& disparity,
    const Mat& validityMask,
    Mat& filledDisparity) const
{
    filledDisparity = disparity.clone();

    int rows = disparity.rows;
    int cols = disparity.cols;

#pragma omp parallel for schedule(static)
    for (int y = 0; y < rows; ++y)
    {
        for (int x = 0; x < cols; ++x)
        {
            if (validityMask.at<uchar>(y, x) == 0)
            {
                filledDisparity.at<float>(y, x) = fillOneInvalidPixel(disparity, validityMask, x, y);
            }
        }
    }
}

float PostProcessor::fillOneInvalidPixel(const Mat& disparity,
    const Mat& validityMask,
    int x, int y) const
{
    int cols = disparity.cols;

    int leftX = x - 1;
    while (leftX >= 0)
    {
        if (validityMask.at<uchar>(y, leftX) != 0)
        {
            break;
        }
        --leftX;
    }

    int rightX = x + 1;
    while (rightX < cols)
    {
        if (validityMask.at<uchar>(y, rightX) != 0)
        {
            break;
        }
        ++rightX;
    }

    bool hasLeft = (leftX >= 0);
    bool hasRight = (rightX < cols);

    if (!hasLeft && !hasRight)
    {
        return disparity.at<float>(y, x);
    }

    if (hasLeft && !hasRight)
    {
        return disparity.at<float>(y, leftX);
    }

    if (!hasLeft && hasRight)
    {
        return disparity.at<float>(y, rightX);
    }

    float dLeft = disparity.at<float>(y, leftX);
    float dRight = disparity.at<float>(y, rightX);

    return min(dLeft, dRight);
}

void PostProcessor::weightedMedianFilter(const Mat& color32,
    const Mat& inputDisparity,
    const Mat& validityMask,
    Mat& outputDisparity) const
{
    outputDisparity = inputDisparity.clone();

    int rows = inputDisparity.rows;
    int cols = inputDisparity.cols;

#pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < rows; ++y)
    {
        for (int x = 0; x < cols; ++x)
        {
            if (postParams_.filterInvalidOnly)
            {
                if (validityMask.at<uchar>(y, x) == 0)
                {
                    outputDisparity.at<float>(y, x) =
                        computeWeightedMedianAtPixel(color32, inputDisparity, validityMask, x, y);
                }
            }
            else
            {
                outputDisparity.at<float>(y, x) =
                    computeWeightedMedianAtPixel(color32, inputDisparity, validityMask, x, y);
            }
        }
    }
}

float PostProcessor::computeWeightedMedianAtPixel(const Mat& color32,
    const Mat& disparity,
    const Mat& validityMask,
    int cx, int cy) const
{
    int rows = disparity.rows;
    int cols = disparity.cols;
    int half = postParams_.medianWindowRadius;

    vector<pair<float, float>> disparityWeightPairs;
    disparityWeightPairs.reserve((2 * half + 1) * (2 * half + 1));

    float totalWeight = 0.0f;

    for (int y = cy - half; y <= cy + half; ++y)
    {
        if (y < 0 || y >= rows)
        {
            continue;
        }

        for (int x = cx - half; x <= cx + half; ++x)
        {
            if (x < 0 || x >= cols)
            {
                continue;
            }

            if (validityMask.at<uchar>(y, x) == 0)
            {
                continue;
            }

            float weight = computeSupportWeight(color32, cx, cy, x, y, costParams_.gamma);
            float d = disparity.at<float>(y, x);

            disparityWeightPairs.push_back(make_pair(d, weight));
            totalWeight += weight;
        }
    }

    if (disparityWeightPairs.empty())
    {
        return disparity.at<float>(cy, cx);
    }

    sort(disparityWeightPairs.begin(), disparityWeightPairs.end(),
        [](const pair<float, float>& a, const pair<float, float>& b)
        {
            return a.first < b.first;
        });

    float halfWeight = totalWeight * 0.5f;
    float accumulatedWeight = 0.0f;

    for (size_t i = 0; i < disparityWeightPairs.size(); ++i)
    {
        accumulatedWeight += disparityWeightPairs[i].second;
        if (accumulatedWeight >= halfWeight)
        {
            return disparityWeightPairs[i].first;
        }
    }

    return disparityWeightPairs.back().first;
}