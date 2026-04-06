#include "web_api.h"

#include <sstream>
#include <stdexcept>

namespace
{
    void appendLog(PatchMatchWebResult& result, const string& message)
    {
        result.logs.push_back(message);
    }

    bool validateBgrImage(const Mat& image, const string& name, string& errorMessage)
    {
        if (image.empty())
        {
            errorMessage = name + " is empty.";
            return false;
        }

        if (image.type() != CV_8UC3)
        {
            errorMessage = name + " must be CV_8UC3.";
            return false;
        }

        return true;
    }

    int clampInt(int value, int low, int high)
    {
        if (value < low)
        {
            return low;
        }
        if (value > high)
        {
            return high;
        }
        return value;
    }

    Mat makeFloatVisualizationMat(const Mat& src)
    {
        if (src.empty())
        {
            return Mat();
        }

        Mat vis;
        normalize(src, vis, 0, 255, NORM_MINMAX, CV_8U);
        return vis;
    }

    Mat makeMaskVisualizationMat(const Mat& src)
    {
        if (src.empty())
        {
            return Mat();
        }

        if (src.type() == CV_8U)
        {
            return src.clone();
        }

        Mat vis;
        src.convertTo(vis, CV_8U);
        return vis;
    }

    Rect computePatchRect(const Mat& image, const PatchMatchWebParameters& params, string& errorMessage)
    {
        if (image.empty())
        {
            errorMessage = "Cannot compute patch because input image is empty.";
            return Rect();
        }

        int patchSize = params.patchSize;
        if (patchSize <= 0)
        {
            errorMessage = "patchSize must be positive.";
            return Rect();
        }

        if (patchSize > image.cols || patchSize > image.rows)
        {
            errorMessage = "patchSize is larger than the input image size.";
            return Rect();
        }

        int x = 0;
        int y = 0;

        if (params.useCenterCrop || params.patchX < 0 || params.patchY < 0)
        {
            x = (image.cols - patchSize) / 2;
            y = (image.rows - patchSize) / 2;
        }
        else
        {
            x = params.patchX;
            y = params.patchY;
        }

        x = clampInt(x, 0, image.cols - patchSize);
        y = clampInt(y, 0, image.rows - patchSize);

        return Rect(x, y, patchSize, patchSize);
    }

    void fillParameterObjects(
        const PatchMatchWebParameters& webParams,
        CostParameters& costParams,
        AggregationParameters& aggParams,
        PatchMatchParameters& patchParams,
        PostProcessParameters& postParams)
    {
        costParams.alpha = webParams.alpha;
        costParams.tauColor = webParams.tauColor;
        costParams.tauGradient = webParams.tauGradient;
        costParams.gamma = webParams.gamma;
        costParams.windowRadius = webParams.windowRadius;

        aggParams.minDisparity = webParams.minDisparity;
        aggParams.maxDisparity = webParams.maxDisparity;
        aggParams.windowRadius = webParams.windowRadius;
        aggParams.outOfRangePenalty = webParams.outOfRangePenalty;

        patchParams.iterations = webParams.iterations;
        patchParams.minDisparity = webParams.minDisparity;
        patchParams.maxDisparity = webParams.maxDisparity;
        patchParams.initialMaxDeltaZ = webParams.initialMaxDeltaZ;
        patchParams.initialMaxDeltaN = webParams.initialMaxDeltaN;
        patchParams.refinementEndDeltaZ = webParams.refinementEndDeltaZ;
        patchParams.randomSeed = webParams.randomSeed;

        postParams.leftRightThreshold = webParams.leftRightThreshold;
        postParams.medianWindowRadius = webParams.medianWindowRadius;
        postParams.filterInvalidOnly = webParams.filterInvalidOnly;
    }
}

PatchMatchWebParameters::PatchMatchWebParameters()
{
    patchX = -1;
    patchY = -1;
    patchSize = 128;
    useCenterCrop = true;

    minDisparity = 0;
    maxDisparity = 60;
    iterations = 3;

    initialMaxDeltaZ = -1.0f;
    initialMaxDeltaN = 1.0f;
    refinementEndDeltaZ = 0.1f;
    randomSeed = 12345u;

    alpha = 0.9f;
    tauColor = 10.0f;
    tauGradient = 2.0f;
    gamma = 10.0f;
    windowRadius = 17;
    outOfRangePenalty = 120.0f;

    leftRightThreshold = 1;
    medianWindowRadius = -1;
    filterInvalidOnly = true;
    runPostProcess = true;
}

PatchMatchWebResult::PatchMatchWebResult()
{
    clear();
}

void PatchMatchWebResult::clear()
{
    leftPatchBgr.release();
    rightPatchBgr.release();

    leftGray.release();
    rightGray.release();
    leftGradX.release();
    leftGradY.release();
    rightGradX.release();
    rightGradY.release();

    leftGrayVis.release();
    rightGrayVis.release();
    leftGradXVis.release();
    leftGradYVis.release();
    rightGradXVis.release();
    rightGradYVis.release();

    leftDispRaw.release();
    rightDispRaw.release();
    leftDispRawVis.release();
    rightDispRawVis.release();

    leftDispFinal.release();
    rightDispFinal.release();
    leftDispFinalVis.release();
    rightDispFinalVis.release();

    leftValidityMask.release();
    rightValidityMask.release();
    leftValidityVis.release();
    rightValidityVis.release();

    usedPatchX = 0;
    usedPatchY = 0;
    usedPatchSize = 0;

    logs.clear();
}

bool runPatchMatchOnPatch(
    const Mat& leftBgr,
    const Mat& rightBgr,
    const PatchMatchWebParameters& params,
    PatchMatchWebResult& result,
    string& errorMessage)
{
    result.clear();
    errorMessage.clear();

    if (!validateBgrImage(leftBgr, "leftBgr", errorMessage))
    {
        return false;
    }

    if (!validateBgrImage(rightBgr, "rightBgr", errorMessage))
    {
        return false;
    }

    if (!checkSameSize(leftBgr, rightBgr))
    {
        errorMessage = "Left and right images must have the same size.";
        return false;
    }

    Rect patchRect = computePatchRect(leftBgr, params, errorMessage);
    if (patchRect.width <= 0 || patchRect.height <= 0)
    {
        return false;
    }

    result.usedPatchX = patchRect.x;
    result.usedPatchY = patchRect.y;
    result.usedPatchSize = patchRect.width;

    appendLog(result, "Cropping local patch from stereo pair.");
    result.leftPatchBgr = leftBgr(patchRect).clone();
    result.rightPatchBgr = rightBgr(patchRect).clone();

    appendLog(result, "Computing grayscale and gradient images.");
    computeGrayAndGradient(result.leftPatchBgr, result.leftGray, result.leftGradX, result.leftGradY);
    computeGrayAndGradient(result.rightPatchBgr, result.rightGray, result.rightGradX, result.rightGradY);

    if (result.leftGray.empty() || result.rightGray.empty() ||
        result.leftGradX.empty() || result.leftGradY.empty() ||
        result.rightGradX.empty() || result.rightGradY.empty())
    {
        errorMessage = "Failed to compute grayscale or gradient images on the cropped patch.";
        return false;
    }

    result.leftGrayVis = makeMaskVisualizationMat(result.leftGray);
    result.rightGrayVis = makeMaskVisualizationMat(result.rightGray);
    result.leftGradXVis = makeFloatVisualizationMat(result.leftGradX);
    result.leftGradYVis = makeFloatVisualizationMat(result.leftGradY);
    result.rightGradXVis = makeFloatVisualizationMat(result.rightGradX);
    result.rightGradYVis = makeFloatVisualizationMat(result.rightGradY);

    Mat leftColor32;
    Mat rightColor32;

    appendLog(result, "Converting cropped patch to CV_32FC3.");
    convertColorToFloat32(result.leftPatchBgr, leftColor32);
    convertColorToFloat32(result.rightPatchBgr, rightColor32);

    if (leftColor32.empty() || rightColor32.empty())
    {
        errorMessage = "Failed to convert cropped patch to CV_32FC3.";
        return false;
    }

    CostParameters costParams;
    AggregationParameters aggParams;
    PatchMatchParameters patchParams;
    PostProcessParameters postParams;

    fillParameterObjects(params, costParams, aggParams, patchParams, postParams);

    if (patchParams.initialMaxDeltaZ <= 0.0f)
    {
        patchParams.initialMaxDeltaZ = patchParams.maxDisparity / 2.0f;
    }

    if (postParams.medianWindowRadius <= 0)
    {
        postParams.medianWindowRadius = costParams.windowRadius;
    }

    appendLog(result, "Running PatchMatch Stereo on the cropped patch.");
    PatchMatchStereo patchMatch(costParams, aggParams, patchParams);

    if (!patchMatch.setInput(
        leftColor32, rightColor32,
        result.leftGradX, result.leftGradY,
        result.rightGradX, result.rightGradY))
    {
        errorMessage = "PatchMatchStereo::setInput failed.";
        return false;
    }

    if (!patchMatch.run())
    {
        errorMessage = "PatchMatchStereo::run failed.";
        return false;
    }

    result.leftDispRaw = patchMatch.getLeftDisparityMap();
    result.rightDispRaw = patchMatch.getRightDisparityMap();

    if (result.leftDispRaw.empty() || result.rightDispRaw.empty())
    {
        errorMessage = "Failed to obtain raw disparity maps from PatchMatchStereo.";
        return false;
    }

    result.leftDispRawVis = makeFloatVisualizationMat(result.leftDispRaw);
    result.rightDispRawVis = makeFloatVisualizationMat(result.rightDispRaw);

    if (params.runPostProcess)
    {
        appendLog(result, "Running post-processing on the cropped patch.");
        PostProcessor postProcessor(costParams, postParams);

        if (!postProcessor.process(
            leftColor32, rightColor32,
            result.leftDispRaw, result.rightDispRaw,
            result.leftDispFinal, result.rightDispFinal,
            result.leftValidityMask, result.rightValidityMask))
        {
            errorMessage = "PostProcessor::process failed.";
            return false;
        }
    }
    else
    {
        appendLog(result, "Skipping post-processing by configuration.");
        result.leftDispFinal = result.leftDispRaw.clone();
        result.rightDispFinal = result.rightDispRaw.clone();
        result.leftValidityMask = Mat(result.leftDispRaw.rows, result.leftDispRaw.cols, CV_8U, Scalar(255));
        result.rightValidityMask = Mat(result.rightDispRaw.rows, result.rightDispRaw.cols, CV_8U, Scalar(255));
    }

    result.leftDispFinalVis = makeFloatVisualizationMat(result.leftDispFinal);
    result.rightDispFinalVis = makeFloatVisualizationMat(result.rightDispFinal);
    result.leftValidityVis = makeMaskVisualizationMat(result.leftValidityMask);
    result.rightValidityVis = makeMaskVisualizationMat(result.rightValidityMask);

    appendLog(result, "PatchMatch web API finished successfully.");
    return true;
}
