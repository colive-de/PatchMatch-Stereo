#include "patchmatch.h"
#include "patchmatch.h"
#include <cfloat>
#ifdef _OPENMP
#include <omp.h>
#endif

PatchMatchParameters::PatchMatchParameters()
{
    iterations = 3;
    minDisparity = 0;
    maxDisparity = 60;

    initialMaxDeltaZ = maxDisparity / 2.0f;
    initialMaxDeltaN = 1.0f;
    refinementEndDeltaZ = 0.1f;

    enableViewPropagation = true;
    enablePlaneRefinement = true;

    randomSeed = 12345u;
}

PatchMatchStereo::PatchMatchStereo()
{
    rows_ = 0;
    cols_ = 0;

    isInputReady_ = false;
    isInitialized_ = false;

    rng_.seed(12345u);
}

PatchMatchStereo::PatchMatchStereo(const CostParameters& costParams,
    const AggregationParameters& aggregationParams,
    const PatchMatchParameters& patchMatchParams)
{
    rows_ = 0;
    cols_ = 0;

    isInputReady_ = false;
    isInitialized_ = false;

    setParameters(costParams, aggregationParams, patchMatchParams);
}

void PatchMatchStereo::setParameters(const CostParameters& costParams,
    const AggregationParameters& aggregationParams,
    const PatchMatchParameters& patchMatchParams)
{
    costParams_ = costParams;
    aggregationParams_ = aggregationParams;
    patchMatchParams_ = patchMatchParams;

    aggregationParams_.minDisparity = patchMatchParams_.minDisparity;
    aggregationParams_.maxDisparity = patchMatchParams_.maxDisparity;
    aggregationParams_.windowRadius = costParams_.windowRadius;

    rng_.seed(patchMatchParams_.randomSeed);
}

bool PatchMatchStereo::setInput(const Mat& leftColor32,
    const Mat& rightColor32,
    const Mat& leftGradX,
    const Mat& leftGradY,
    const Mat& rightGradX,
    const Mat& rightGradY)
{
    resetState();

    color_[0] = leftColor32.clone();
    color_[1] = rightColor32.clone();

    gradX_[0] = leftGradX.clone();
    gradY_[0] = leftGradY.clone();
    gradX_[1] = rightGradX.clone();
    gradY_[1] = rightGradY.clone();

    if (!validateInputImages())
    {
        resetState();
        return false;
    }

    rows_ = color_[0].rows;
    cols_ = color_[0].cols;

    isInputReady_ = true;
    return true;
}

bool PatchMatchStereo::initialize()
{
    if (!isInputReady_)
    {
        cerr << "PatchMatchStereo::initialize failed because input is not ready." << endl;
        return false;
    }

    cout << "[PatchMatch] Initializing plane containers and cost maps..." << endl;

    planes_[0].create(rows_, cols_);
    planes_[1].create(rows_, cols_);

    costMap_[0] = Mat(rows_, cols_, CV_32F, Scalar(FLT_MAX));
    costMap_[1] = Mat(rows_, cols_, CV_32F, Scalar(FLT_MAX));

    disparityMap_[0] = Mat(rows_, cols_, CV_32F, Scalar(0.0f));
    disparityMap_[1] = Mat(rows_, cols_, CV_32F, Scalar(0.0f));

    cout << "[PatchMatch] Random plane initialization for left view..." << endl;
    initializeRandomPlanesForView(0);

    cout << "[PatchMatch] Random plane initialization for right view..." << endl;
    initializeRandomPlanesForView(1);

    cout << "[PatchMatch] Evaluating initial costs..." << endl;
    evaluateAllInitialCosts();

    cout << "[PatchMatch] Initial disparity maps computation..." << endl;
    computeDisparityMaps();

    isInitialized_ = true;

    cout << "[PatchMatch] Initialization finished." << endl;
    return true;
}

bool PatchMatchStereo::run()
{
    if (!isInputReady_)
    {
        cerr << "PatchMatchStereo::run failed because input is not ready." << endl;
        return false;
    }

    if (!isInitialized_)
    {
        if (!initialize())
        {
            return false;
        }
    }

    cout << "[PatchMatch] Starting optimization..." << endl;

    for (int iter = 0; iter < patchMatchParams_.iterations; ++iter)
    {
        cout << "[PatchMatch] Iteration " << (iter + 1)
            << " / " << patchMatchParams_.iterations
            << " - processing left view..." << endl;
        processView(0, iter);

        cout << "[PatchMatch] Iteration " << (iter + 1)
            << " / " << patchMatchParams_.iterations
            << " - processing right view..." << endl;
        processView(1, iter);
    }

    cout << "[PatchMatch] Final disparity map computation..." << endl;
    computeDisparityMaps();

    cout << "[PatchMatch] Optimization finished." << endl;
    return true;
}

void PatchMatchStereo::computeDisparityMaps()
{
    if (planes_[0].empty() || planes_[1].empty())
    {
        return;
    }

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < rows_; ++y)
    {
        for (int x = 0; x < cols_; ++x)
        {
            disparityMap_[0].at<float>(y, x) =
                planes_[0](y, x).disparityAt(static_cast<float>(x), static_cast<float>(y));

            disparityMap_[1].at<float>(y, x) =
                planes_[1](y, x).disparityAt(static_cast<float>(x), static_cast<float>(y));
        }
    }
}

Mat PatchMatchStereo::getLeftDisparityMap() const
{
    return disparityMap_[0].clone();
}

Mat PatchMatchStereo::getRightDisparityMap() const
{
    return disparityMap_[1].clone();
}

const Matrix2D<Plane>& PatchMatchStereo::getLeftPlanes() const
{
    return planes_[0];
}

const Matrix2D<Plane>& PatchMatchStereo::getRightPlanes() const
{
    return planes_[1];
}

bool PatchMatchStereo::validateInputImages() const
{
    if (color_[0].empty() || color_[1].empty() ||
        gradX_[0].empty() || gradY_[0].empty() ||
        gradX_[1].empty() || gradY_[1].empty())
    {
        cerr << "PatchMatchStereo input validation failed: one or more input matrices are empty." << endl;
        return false;
    }

    if (color_[0].type() != CV_32FC3 || color_[1].type() != CV_32FC3)
    {
        cerr << "PatchMatchStereo input validation failed: color images must be CV_32FC3." << endl;
        return false;
    }

    if (gradX_[0].type() != CV_32F || gradY_[0].type() != CV_32F ||
        gradX_[1].type() != CV_32F || gradY_[1].type() != CV_32F)
    {
        cerr << "PatchMatchStereo input validation failed: gradient images must be CV_32F." << endl;
        return false;
    }

    if (color_[0].rows != color_[1].rows || color_[0].cols != color_[1].cols)
    {
        cerr << "PatchMatchStereo input validation failed: left/right color image sizes do not match." << endl;
        return false;
    }

    if (gradX_[0].rows != color_[0].rows || gradX_[0].cols != color_[0].cols ||
        gradY_[0].rows != color_[0].rows || gradY_[0].cols != color_[0].cols ||
        gradX_[1].rows != color_[1].rows || gradX_[1].cols != color_[1].cols ||
        gradY_[1].rows != color_[1].rows || gradY_[1].cols != color_[1].cols)
    {
        cerr << "PatchMatchStereo input validation failed: gradient image sizes do not match color images." << endl;
        return false;
    }

    return true;
}

void PatchMatchStereo::resetState()
{
    color_[0].release();
    color_[1].release();

    gradX_[0].release();
    gradY_[0].release();
    gradX_[1].release();
    gradY_[1].release();

    costMap_[0].release();
    costMap_[1].release();

    disparityMap_[0].release();
    disparityMap_[1].release();

    planes_[0] = Matrix2D<Plane>();
    planes_[1] = Matrix2D<Plane>();

    rows_ = 0;
    cols_ = 0;

    isInputReady_ = false;
    isInitialized_ = false;
}

void PatchMatchStereo::initializeRandomPlanesForView(int viewIndex)
{
    if (!isValidViewIndex(viewIndex))
    {
        return;
    }

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < rows_; ++y)
    {
        for (int x = 0; x < cols_; ++x)
        {
            planes_[viewIndex](y, x) = generateRandomPlaneAtPixelDeterministic(viewIndex, x, y);
        }
    }
}

Plane PatchMatchStereo::generateRandomPlaneAtPixel(int x, int y)
{
    float z = randomFloat(static_cast<float>(patchMatchParams_.minDisparity),
        static_cast<float>(patchMatchParams_.maxDisparity));

    Vec3f point(static_cast<float>(x), static_cast<float>(y), z);
    Vec3f normal = generateRandomUnitNormal();

    return Plane(point, normal);
}

float PatchMatchStereo::evaluatePlaneCostAtPixel(int viewIndex, int x, int y, const Plane& plane, float earlyStopCost) const
{
    if (!isValidViewIndex(viewIndex))
    {
        return FLT_MAX;
    }

    int targetViewIndex = 1 - viewIndex;

    return computeAggregatedCost(
        color_[viewIndex], color_[targetViewIndex],
        gradX_[viewIndex], gradY_[viewIndex],
        gradX_[targetViewIndex], gradY_[targetViewIndex],
        x, y,
        plane,
        viewIndex,
        costParams_,
        aggregationParams_,
        earlyStopCost
    );
}

void PatchMatchStereo::evaluateAllInitialCosts()
{
    for (int viewIndex = 0; viewIndex < 2; ++viewIndex)
    {
        #pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < rows_; ++y)
        {
            for (int x = 0; x < cols_; ++x)
            {
                costMap_[viewIndex].at<float>(y, x) =
                    evaluatePlaneCostAtPixel(viewIndex, x, y, planes_[viewIndex](y, x), FLT_MAX);
            }
        }
    }
}

void PatchMatchStereo::processView(int viewIndex, int iterationIndex)
{
    bool forward = (iterationIndex % 2 == 0);

    cout << "[PatchMatch] View " << viewIndex
        << ", iteration " << (iterationIndex + 1)
        << " started." << endl;

    if (forward)
    {
        for (int y = 0; y < rows_; ++y)
        {
            if (y % 20 == 0)
            {
                cout << "[PatchMatch] View " << viewIndex
                    << ", iteration " << (iterationIndex + 1)
                    << ", row " << y << " / " << rows_ << endl;
            }

            for (int x = 0; x < cols_; ++x)
            {
                processPixel(viewIndex, x, y, iterationIndex);
            }
        }
    }
    else
    {
        for (int y = rows_ - 1; y >= 0; --y)
        {
            if (y % 20 == 0)
            {
                cout << "[PatchMatch] View " << viewIndex
                    << ", iteration " << (iterationIndex + 1)
                    << ", row " << y << " / " << rows_ << endl;
            }

            for (int x = cols_ - 1; x >= 0; --x)
            {
                processPixel(viewIndex, x, y, iterationIndex);
            }
        }
    }

    cout << "[PatchMatch] View " << viewIndex
        << ", iteration " << (iterationIndex + 1)
        << " finished." << endl;
}

void PatchMatchStereo::processPixel(int viewIndex, int x, int y, int iterationIndex)
{
    spatialPropagation(viewIndex, x, y, iterationIndex);
    planeRefinement(viewIndex, x, y);
    viewPropagation(viewIndex, x, y);
}

void PatchMatchStereo::spatialPropagation(int viewIndex, int x, int y, int iterationIndex)
{
    bool forward = (iterationIndex % 2 == 0);

    if (forward)
    {
        if (isInsideCurrentImage(x - 1, y))
        {
            tryUpdatePlane(viewIndex, x, y, planes_[viewIndex](y, x - 1));
        }

        if (isInsideCurrentImage(x, y - 1))
        {
            tryUpdatePlane(viewIndex, x, y, planes_[viewIndex](y - 1, x));
        }
    }
    else
    {
        if (isInsideCurrentImage(x + 1, y))
        {
            tryUpdatePlane(viewIndex, x, y, planes_[viewIndex](y, x + 1));
        }

        if (isInsideCurrentImage(x, y + 1))
        {
            tryUpdatePlane(viewIndex, x, y, planes_[viewIndex](y + 1, x));
        }
    }
}

void PatchMatchStereo::viewPropagation(int viewIndex, int x, int y)
{
    int targetViewIndex = 1 - viewIndex;

    const Plane& currentPlane = planes_[viewIndex](y, x);

    int sign = (viewIndex == 0) ? -1 : 1;

    int matchedX = 0;
    int matchedY = 0;
    Plane transformedPlane = currentPlane.viewTransform(x, y, sign, matchedX, matchedY);

    if (!transformedPlane.isValid())
    {
        return;
    }

    if (!isInsideCurrentImage(matchedX, matchedY))
    {
        return;
    }

    float candidateCost = evaluatePlaneCostAtPixel(targetViewIndex, matchedX, matchedY, transformedPlane);
    float& oldCost = costMap_[targetViewIndex].at<float>(matchedY, matchedX);

    if (candidateCost < oldCost)
    {
        planes_[targetViewIndex](matchedY, matchedX) = transformedPlane;
        oldCost = candidateCost;
    }
}

void PatchMatchStereo::planeRefinement(int viewIndex, int x, int y)
{
    float maxDeltaZ = patchMatchParams_.initialMaxDeltaZ;
    float maxDeltaN = patchMatchParams_.initialMaxDeltaN;

    const Plane& basePlane = planes_[viewIndex](y, x);

    while (maxDeltaZ >= patchMatchParams_.refinementEndDeltaZ)
    {
        float currentDisparity = basePlane.disparityAt(static_cast<float>(x), static_cast<float>(y));
        float deltaZ = randomFloat(-maxDeltaZ, maxDeltaZ);

        Vec3f point(static_cast<float>(x), static_cast<float>(y), currentDisparity + deltaZ);

        Vec3f oldNormal = basePlane.getNormal();
        Vec3f deltaNormal(
            randomFloat(-maxDeltaN, maxDeltaN),
            randomFloat(-maxDeltaN, maxDeltaN),
            randomFloat(-maxDeltaN, maxDeltaN)
        );

        Vec3f newNormal = oldNormal + deltaNormal;

        float normalNorm = norm(newNormal);
        if (normalNorm < 1e-6f)
        {
            maxDeltaZ *= 0.5f;
            maxDeltaN *= 0.5f;
            continue;
        }

        newNormal = newNormal / normalNorm;

        Plane candidatePlane(point, newNormal);
        if (candidatePlane.isValid())
        {
            tryUpdatePlane(viewIndex, x, y, candidatePlane);
        }

        maxDeltaZ *= 0.5f;
        maxDeltaN *= 0.5f;
    }
}

void PatchMatchStereo::tryUpdatePlane(int viewIndex, int x, int y, const Plane& candidatePlane)
{
    if (!candidatePlane.isValid())
    {
        return;
    }

    float& oldCost = costMap_[viewIndex].at<float>(y, x);

    float candidateCost = evaluatePlaneCostAtPixel(
        viewIndex, x, y,
        candidatePlane,
        oldCost
    );

    if (candidateCost < oldCost)
    {
        planes_[viewIndex](y, x) = candidatePlane;
        oldCost = candidateCost;
    }
}

float PatchMatchStereo::randomFloat(float minValue, float maxValue)
{
    uniform_real_distribution<float> distribution(minValue, maxValue);
    return distribution(rng_);
}

Vec3f PatchMatchStereo::generateRandomUnitNormal()
{
    while (true)
    {
        float nx = randomFloat(-1.0f, 1.0f);
        float ny = randomFloat(-1.0f, 1.0f);
        float nz = randomFloat(-1.0f, 1.0f);

        Vec3f normal(nx, ny, nz);
        float value = norm(normal);

        if (value < 1e-6f)
        {
            continue;
        }

        normal = normal / value;

        if (fabs(normal[2]) < 1e-4f)
        {
            continue;
        }

        return normal;
    }
}

bool PatchMatchStereo::isValidViewIndex(int viewIndex) const
{
    return (viewIndex == 0 || viewIndex == 1);
}

bool PatchMatchStereo::isInsideCurrentImage(int x, int y) const
{
    return (x >= 0 && x < cols_ && y >= 0 && y < rows_);
}

Plane PatchMatchStereo::generateRandomPlaneAtPixelDeterministic(int viewIndex, int x, int y) const
{
    unsigned int seed = patchMatchParams_.randomSeed
        ^ static_cast<unsigned int>(viewIndex * 73856093)
        ^ static_cast<unsigned int>(x * 19349663)
        ^ static_cast<unsigned int>(y * 83492791);

    mt19937 localRng(seed);

    uniform_real_distribution<float> disparityDist(
        static_cast<float>(patchMatchParams_.minDisparity),
        static_cast<float>(patchMatchParams_.maxDisparity)
    );

    uniform_real_distribution<float> normalDist(-1.0f, 1.0f);

    float z = disparityDist(localRng);

    Vec3f normal;
    while (true)
    {
        normal = Vec3f(
            normalDist(localRng),
            normalDist(localRng),
            normalDist(localRng)
        );

        float n = norm(normal);
        if (n < 1e-6f)
        {
            continue;
        }

        normal = normal / n;

        if (fabs(normal[2]) < 1e-4f)
        {
            continue;
        }

        break;
    }

    Vec3f point(static_cast<float>(x), static_cast<float>(y), z);
    return Plane(point, normal);
}

