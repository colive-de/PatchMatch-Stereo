#pragma once
#ifndef WEB_API_H
#define WEB_API_H

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

#include "io_utils.h"
#include "cost.h"
#include "aggregator.h"
#include "patchmatch.h"
#include "postprocess.h"

using namespace std;
using namespace cv;

struct PatchMatchWebParameters
{
    int patchX;
    int patchY;
    int patchSize;
    bool useCenterCrop;

    int minDisparity;
    int maxDisparity;
    int iterations;

    float initialMaxDeltaZ;
    float initialMaxDeltaN;
    float refinementEndDeltaZ;
    unsigned int randomSeed;

    float alpha;
    float tauColor;
    float tauGradient;
    float gamma;
    int windowRadius;
    float outOfRangePenalty;

    int leftRightThreshold;
    int medianWindowRadius;
    bool filterInvalidOnly;
    bool runPostProcess;

    PatchMatchWebParameters();
};

struct PatchMatchWebResult
{
    Mat leftPatchBgr;
    Mat rightPatchBgr;

    Mat leftGray;
    Mat rightGray;
    Mat leftGradX;
    Mat leftGradY;
    Mat rightGradX;
    Mat rightGradY;

    Mat leftGrayVis;
    Mat rightGrayVis;
    Mat leftGradXVis;
    Mat leftGradYVis;
    Mat rightGradXVis;
    Mat rightGradYVis;

    Mat leftDispRaw;
    Mat rightDispRaw;
    Mat leftDispRawVis;
    Mat rightDispRawVis;

    Mat leftDispFinal;
    Mat rightDispFinal;
    Mat leftDispFinalVis;
    Mat rightDispFinalVis;

    Mat leftValidityMask;
    Mat rightValidityMask;
    Mat leftValidityVis;
    Mat rightValidityVis;

    int usedPatchX;
    int usedPatchY;
    int usedPatchSize;

    vector<string> logs;

    PatchMatchWebResult();
    void clear();
};

bool runPatchMatchOnPatch(
    const Mat& leftBgr,
    const Mat& rightBgr,
    const PatchMatchWebParameters& params,
    PatchMatchWebResult& result,
    string& errorMessage);

#endif
