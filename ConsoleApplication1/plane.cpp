#include "plane.h"

Plane::Plane()
{
    point_ = Vec3f(0.0f, 0.0f, 0.0f);
    normal_ = Vec3f(0.0f, 0.0f, 1.0f);
    coeff_ = Vec3f(0.0f, 0.0f, 0.0f);
}

Plane::Plane(float a, float b, float c)
{
    setCoefficients(a, b, c);
}

Plane::Plane(const Vec3f& point, const Vec3f& normal)
{
    setFromPointNormal(point, normal);
}


// // 从“系数”推导“法向量”,也就是从 z = ax + by + c 推导出法向量 (-a, -b, 1)，并归一化。
void Plane::setCoefficients(float a, float b, float c)
{
    coeff_[0] = a;
    coeff_[1] = b;
    coeff_[2] = c;

    point_ = Vec3f(0.0f, 0.0f, c);

    Vec3f n(-a, -b, 1.0f);
    float normValue = norm(n);

    if (normValue < 1e-6f)
    {
        normal_ = Vec3f(0.0f, 0.0f, 1.0f);
    }
    else
    {
        normal_ = n / normValue;
    }
}


// 当我们在 3D 空间中对平面进行了旋转、平移等几何变换后，我们只知道它新的坐标点和新的法向量，需要反推出新的 z = ax + by + c 供后续算视差使用。
void Plane::setFromPointNormal(const Vec3f& point, const Vec3f& normal)
{
    point_ = point;

    float normValue = norm(normal);
    if (normValue < 1e-6f)
    {
        normal_ = Vec3f(0.0f, 0.0f, 1.0f);
        coeff_ = Vec3f(0.0f, 0.0f, point[2]);
        return;
    }

    normal_ = normal / normValue;

    float nz = normal_[2];

    if (fabs(nz) < 1e-6f)
    {
        if (nz >= 0.0f)
        {
            nz = 1e-6f;
        }
        else
        {
            nz = -1e-6f;
        }
        normal_[2] = nz;

        float renorm = norm(normal_);
        normal_ = normal_ / renorm;
        nz = normal_[2];
    }

    float a = -normal_[0] / nz;
    float b = -normal_[1] / nz;
    float c = (normal_[0] * point_[0] + normal_[1] * point_[1] + normal_[2] * point_[2]) / nz;

    coeff_ = Vec3f(a, b, c);
}

float Plane::getA() const
{
    return coeff_[0];
}

float Plane::getB() const
{
    return coeff_[1];
}

float Plane::getC() const
{
    return coeff_[2];
}

Vec3f Plane::getPoint() const
{
    return point_;
}

Vec3f Plane::getNormal() const
{
    return normal_;
}

Vec3f Plane::getCoefficients() const
{
    return coeff_;
}

float Plane::disparityAt(float x, float y) const
{
    return coeff_[0] * x + coeff_[1] * y + coeff_[2];
}

bool Plane::isValid() const
{
    if (!isfinite(coeff_[0]) || !isfinite(coeff_[1]) || !isfinite(coeff_[2]))
    {
        return false;
    }

    if (!isfinite(normal_[0]) || !isfinite(normal_[1]) || !isfinite(normal_[2]))
    {
        return false;
    }

    if (!isfinite(point_[0]) || !isfinite(point_[1]) || !isfinite(point_[2]))
    {
        return false;
    }

    if (fabs(normal_[2]) < 1e-8f)
    {
        return false;
    }

    return true;
}

Plane Plane::viewTransform(int x, int y, int sign, int& qx, int& qy) const
{
    float z = disparityAt((float)x, (float)y);

    qx = cvRound((float)x + sign * z);
    qy = y;

    Vec3f newPoint((float)qx, (float)qy, z);
    Plane transformedPlane(newPoint, normal_);

    return transformedPlane;
}