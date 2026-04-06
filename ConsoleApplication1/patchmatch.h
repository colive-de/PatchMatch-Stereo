#pragma once
#ifndef PATCHMATCH_H
#define PATCHMATCH_H

#include <iostream>
#include <vector>
#include <random>
#include <limits>
#include <opencv2/opencv.hpp>
#include "plane.h"
#include "cost.h"
#include "aggregator.h"

using namespace std;
using namespace cv;

template <typename T>
class Matrix2D
{
public:
    Matrix2D();
    Matrix2D(int rows, int cols);
    Matrix2D(int rows, int cols, const T& initialValue);

    void create(int rows, int cols);
    void create(int rows, int cols, const T& initialValue);

    bool empty() const;

    int rows() const;
    int cols() const;

    T& operator()(int row, int col);
    const T& operator()(int row, int col) const;

private:
    int rows_;
    int cols_;
    vector<T> data_;
};

struct PatchMatchParameters
{
    int iterations;
    int minDisparity;
    int maxDisparity;

    float initialMaxDeltaZ;
    float initialMaxDeltaN;
    float refinementEndDeltaZ;

    bool enableViewPropagation;
    bool enablePlaneRefinement;

    unsigned int randomSeed;

    PatchMatchParameters();
};

class PatchMatchStereo
{
public:
    PatchMatchStereo();
    PatchMatchStereo(const CostParameters& costParams,
        const AggregationParameters& aggregationParams,
        const PatchMatchParameters& patchMatchParams);

    void setParameters(const CostParameters& costParams,
        const AggregationParameters& aggregationParams,
        const PatchMatchParameters& patchMatchParams);

    bool setInput(const Mat& leftColor32,
        const Mat& rightColor32,
        const Mat& leftGradX,
        const Mat& leftGradY,
        const Mat& rightGradX,
        const Mat& rightGradY);

    bool initialize();
    bool run();

    void computeDisparityMaps();

    Mat getLeftDisparityMap() const;
    Mat getRightDisparityMap() const;

    const Matrix2D<Plane>& getLeftPlanes() const;
    const Matrix2D<Plane>& getRightPlanes() const;

private:
    bool validateInputImages() const;
    void resetState();

    void initializeRandomPlanesForView(int viewIndex);
    Plane generateRandomPlaneAtPixel(int x, int y);

    float evaluatePlaneCostAtPixel(int viewIndex, int x, int y, const Plane& plane, float earlyStopCost = FLT_MAX) const;
    Plane generateRandomPlaneAtPixelDeterministic(int viewIndex, int x, int y) const;
    void evaluateAllInitialCosts();

    void processView(int viewIndex, int iterationIndex);
    void processPixel(int viewIndex, int x, int y, int iterationIndex);

    void spatialPropagation(int viewIndex, int x, int y, int iterationIndex);
    void viewPropagation(int viewIndex, int x, int y);
    void planeRefinement(int viewIndex, int x, int y);

    void tryUpdatePlane(int viewIndex, int x, int y, const Plane& candidatePlane);

    float randomFloat(float minValue, float maxValue);
    Vec3f generateRandomUnitNormal();

    bool isValidViewIndex(int viewIndex) const;
    bool isInsideCurrentImage(int x, int y) const;

private:
    Mat color_[2];
    Mat gradX_[2];
    Mat gradY_[2];

    Matrix2D<Plane> planes_[2];
    Mat costMap_[2];
    Mat disparityMap_[2];

    int rows_;
    int cols_;

    bool isInputReady_;
    bool isInitialized_;

    CostParameters costParams_;
    AggregationParameters aggregationParams_;
    PatchMatchParameters patchMatchParams_;

    mt19937 rng_;
};


// =========================
// Matrix2D inline template implementation
// =========================

template <typename T>
Matrix2D<T>::Matrix2D()
{
    rows_ = 0;
    cols_ = 0;
}

template <typename T>
Matrix2D<T>::Matrix2D(int rows, int cols)
{
    create(rows, cols);
}

template <typename T>
Matrix2D<T>::Matrix2D(int rows, int cols, const T& initialValue)
{
    create(rows, cols, initialValue);
}

template <typename T>
void Matrix2D<T>::create(int rows, int cols)
{
    rows_ = rows;
    cols_ = cols;
    data_.assign(rows_ * cols_, T());
}

template <typename T>
void Matrix2D<T>::create(int rows, int cols, const T& initialValue)
{
    rows_ = rows;
    cols_ = cols;
    data_.assign(rows_ * cols_, initialValue);
}

template <typename T>
bool Matrix2D<T>::empty() const
{
    return data_.empty();
}

template <typename T>
int Matrix2D<T>::rows() const
{
    return rows_;
}

template <typename T>
int Matrix2D<T>::cols() const
{
    return cols_;
}

template <typename T>
T& Matrix2D<T>::operator()(int row, int col)
{
    return data_[row * cols_ + col];
}

template <typename T>
const T& Matrix2D<T>::operator()(int row, int col) const
{
    return data_[row * cols_ + col];
}

#endif