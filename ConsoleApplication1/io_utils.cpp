#include "io_utils.h"

bool loadImage(const string& path, Mat& image, int flags)
{
    image = imread(path, flags);
    return !image.empty();
}

bool loadStereoImages(const string& leftPath, const string& rightPath, Mat& left, Mat& right)
{
    if (!loadImage(leftPath, left, IMREAD_COLOR))
    {
        cerr << "Failed to load left image: " << leftPath << endl;
        return false;
    }

    if (!loadImage(rightPath, right, IMREAD_COLOR))
    {
        cerr << "Failed to load right image: " << rightPath << endl;
        return false;
    }

    if (!checkSameSize(left, right))
    {
        return false;
    }

    return true;
}

bool checkImage(const Mat& img, const string& name)
{
    if (img.empty())
    {
        cerr << "Image is empty: " << name << endl;
        return false;
    }

    return true;
}

bool checkSameSize(const Mat& left, const Mat& right)
{
    if (left.empty() || right.empty())
    {
        cerr << "Cannot compare image sizes because one or both images are empty." << endl;
        return false;
    }

    if (left.rows != right.rows || left.cols != right.cols)
    {
        cerr << "Left and right images must have the same size." << endl;
        cerr << "Left size : " << left.cols << " x " << left.rows << endl;
        cerr << "Right size: " << right.cols << " x " << right.rows << endl;
        return false;
    }

    return true;
}

bool savePairImage(const Mat& left, const Mat& right, const string& savePath)
{
    if (left.empty() || right.empty())
    {
        cerr << "Cannot save pair image because one or both images are empty." << endl;
        return false;
    }

    if (!checkSameSize(left, right))
    {
        return false;
    }

    Mat pair(left.rows, left.cols + right.cols, CV_8UC3);

    left.copyTo(pair(Rect(0, 0, left.cols, left.rows)));
    right.copyTo(pair(Rect(left.cols, 0, right.cols, right.rows)));

    if (!imwrite(savePath, pair))
    {
        cerr << "Failed to save pair image: " << savePath << endl;
        return false;
    }

    return true;
}

void computeGrayAndGradient(const Mat& color, Mat& gray, Mat& gradX, Mat& gradY)
{
    if (color.empty())
    {
        cerr << "Input color image is empty in computeGrayAndGradient." << endl;
        gray.release();
        gradX.release();
        gradY.release();
        return;
    }

    Mat grayInput;

    if (color.channels() == 3)
    {
        cvtColor(color, grayInput, COLOR_BGR2GRAY);
    }
    else if (color.channels() == 1)
    {
        grayInput = color.clone();
    }
    else
    {
        cerr << "Unsupported number of channels in computeGrayAndGradient." << endl;
        gray.release();
        gradX.release();
        gradY.release();
        return;
    }

    gray = grayInput.clone();

    Sobel(grayInput, gradX, CV_32F, 1, 0, 3, 1.0, 0.0, BORDER_DEFAULT);
    Sobel(grayInput, gradY, CV_32F, 0, 1, 3, 1.0, 0.0, BORDER_DEFAULT);

    gradX = gradX / 8.0f;
    gradY = gradY / 8.0f;
}

bool saveGrayImage(const Mat& gray, const string& savePath)
{
    if (gray.empty())
    {
        cerr << "Cannot save gray image because input is empty: " << savePath << endl;
        return false;
    }

    Mat output;

    if (gray.type() == CV_8U)
    {
        output = gray;
    }
    else
    {
        normalize(gray, output, 0, 255, NORM_MINMAX, CV_8U);
    }

    if (!imwrite(savePath, output))
    {
        cerr << "Failed to save gray image: " << savePath << endl;
        return false;
    }

    return true;
}

bool saveFloatVisualization(const Mat& src, const string& savePath)
{
    if (src.empty())
    {
        cerr << "Cannot save float visualization because input is empty: " << savePath << endl;
        return false;
    }

    Mat vis;
    normalize(src, vis, 0, 255, NORM_MINMAX, CV_8U);

    if (!imwrite(savePath, vis))
    {
        cerr << "Failed to save float visualization: " << savePath << endl;
        return false;
    }

    return true;
}

bool saveGradientVisualization(const Mat& grad, const string& savePath)
{
    return saveFloatVisualization(grad, savePath);
}

void convertColorToFloat32(const Mat& src, Mat& dst)
{
    if (src.empty())
    {
        cerr << "Input image is empty in convertColorToFloat32." << endl;
        dst.release();
        return;
    }

    if (src.channels() != 3)
    {
        cerr << "Input image must have 3 channels in convertColorToFloat32." << endl;
        dst.release();
        return;
    }

    src.convertTo(dst, CV_32FC3);
}