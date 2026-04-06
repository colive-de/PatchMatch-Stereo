//#include <iostream>
//#include <fstream>
//#include <sstream>
//#include <string>
//#include <vector>
//#include <direct.h>
//#include <sys/stat.h>
//#include <errno.h>
//#include <opencv2/opencv.hpp>
//
//#include "web_api.h"
//
//using namespace std;
//using namespace cv;
//
//static string jsonEscape(const string& s)
//{
//    string out;
//    out.reserve(s.size() + 16);
//
//    for (size_t i = 0; i < s.size(); ++i)
//    {
//        char c = s[i];
//        switch (c)
//        {
//        case '\"': out += "\\\""; break;
//        case '\\': out += "\\\\"; break;
//        case '\n': out += "\\n"; break;
//        case '\r': out += "\\r"; break;
//        case '\t': out += "\\t"; break;
//        default: out += c; break;
//        }
//    }
//
//    return out;
//}
//
//static bool parseInt(const string& value, int& output)
//{
//    try
//    {
//        size_t idx = 0;
//        int parsed = stoi(value, &idx);
//        if (idx != value.size())
//        {
//            return false;
//        }
//        output = parsed;
//        return true;
//    }
//    catch (...)
//    {
//        return false;
//    }
//}
//
//static bool directoryExists(const string& dir)
//{
//    struct _stat info;
//    if (_stat(dir.c_str(), &info) != 0)
//    {
//        return false;
//    }
//    return (info.st_mode & _S_IFDIR) != 0;
//}
//
//static bool createDirectoryRecursive(const string& dir)
//{
//    if (dir.empty())
//    {
//        return false;
//    }
//
//    if (directoryExists(dir))
//    {
//        return true;
//    }
//
//    string normalized = dir;
//    for (size_t i = 0; i < normalized.size(); ++i)
//    {
//        if (normalized[i] == '/')
//        {
//            normalized[i] = '\\';
//        }
//    }
//
//    string current;
//    for (size_t i = 0; i < normalized.size(); ++i)
//    {
//        char ch = normalized[i];
//        current += ch;
//
//        if (ch == '\\' || ch == '/')
//        {
//            if (current.size() == 3 && current[1] == ':')
//            {
//                continue;
//            }
//
//            if (!current.empty() && !directoryExists(current))
//            {
//                if (_mkdir(current.c_str()) != 0 && errno != EEXIST)
//                {
//                    return false;
//                }
//            }
//        }
//    }
//
//    if (!directoryExists(normalized))
//    {
//        if (_mkdir(normalized.c_str()) != 0 && errno != EEXIST)
//        {
//            return false;
//        }
//    }
//
//    return directoryExists(normalized);
//}
//
//static string joinPath(const string& dir, const string& fileName)
//{
//    if (dir.empty())
//    {
//        return fileName;
//    }
//
//    char last = dir[dir.size() - 1];
//    if (last == '\\' || last == '/')
//    {
//        return dir + fileName;
//    }
//
//    return dir + "\\" + fileName;
//}
//
//static bool writeJsonResult(
//    const string& jsonPath,
//    bool success,
//    const string& message,
//    const PatchMatchWebResult& result)
//{
//    ofstream ofs(jsonPath.c_str(), ios::out | ios::trunc);
//    if (!ofs.is_open())
//    {
//        return false;
//    }
//
//    ofs << "{\n";
//    ofs << "  \"success\": " << (success ? "true" : "false") << ",\n";
//    ofs << "  \"message\": \"" << jsonEscape(message) << "\"";
//
//    if (success)
//    {
//        ofs << ",\n";
//        ofs << "  \"usedPatchX\": " << result.usedPatchX << ",\n";
//        ofs << "  \"usedPatchY\": " << result.usedPatchY << ",\n";
//        ofs << "  \"usedPatchSize\": " << result.usedPatchSize << ",\n";
//        ofs << "  \"logs\": [\n";
//
//        for (size_t i = 0; i < result.logs.size(); ++i)
//        {
//            ofs << "    \"" << jsonEscape(result.logs[i]) << "\"";
//            if (i + 1 != result.logs.size())
//            {
//                ofs << ",";
//            }
//            ofs << "\n";
//        }
//
//        ofs << "  ]\n";
//    }
//    else
//    {
//        ofs << "\n";
//    }
//
//    ofs << "}\n";
//    return true;
//}
//
//static bool saveArtifacts(const string& outDir, const PatchMatchWebResult& result)
//{
//    vector<pair<string, Mat> > outputs;
//    outputs.push_back(make_pair("left_patch.png", result.leftPatchBgr));
//    outputs.push_back(make_pair("right_patch.png", result.rightPatchBgr));
//    outputs.push_back(make_pair("left_gray.png", result.leftGrayVis));
//    outputs.push_back(make_pair("right_gray.png", result.rightGrayVis));
//    outputs.push_back(make_pair("left_grad_x.png", result.leftGradXVis));
//    outputs.push_back(make_pair("left_grad_y.png", result.leftGradYVis));
//    outputs.push_back(make_pair("right_grad_x.png", result.rightGradXVis));
//    outputs.push_back(make_pair("right_grad_y.png", result.rightGradYVis));
//    outputs.push_back(make_pair("left_disp_raw.png", result.leftDispRawVis));
//    outputs.push_back(make_pair("right_disp_raw.png", result.rightDispRawVis));
//    outputs.push_back(make_pair("left_disp_final.png", result.leftDispFinalVis));
//    outputs.push_back(make_pair("right_disp_final.png", result.rightDispFinalVis));
//    outputs.push_back(make_pair("left_validity.png", result.leftValidityVis));
//    outputs.push_back(make_pair("right_validity.png", result.rightValidityVis));
//
//    for (size_t i = 0; i < outputs.size(); ++i)
//    {
//        if (outputs[i].second.empty())
//        {
//            continue;
//        }
//
//        string savePath = joinPath(outDir, outputs[i].first);
//        if (!imwrite(savePath, outputs[i].second))
//        {
//            return false;
//        }
//    }
//
//    return true;
//}
//
//int main(int argc, char* argv[])
//{
//    if (argc < 11)
//    {
//        cerr << "Usage: patchmatch_runner <left> <right> <out_dir> <patch_x> <patch_y> <patch_size> <min_disp> <max_disp> <iterations> <run_post>" << endl;
//        return 2;
//    }
//
//    string leftPath = argv[1];
//    string rightPath = argv[2];
//    string outDir = argv[3];
//
//    int patchX = 0;
//    int patchY = 0;
//    int patchSize = 128;
//    int minDisp = 0;
//    int maxDisp = 60;
//    int iterations = 3;
//    int runPost = 1;
//
//    if (!parseInt(argv[4], patchX) ||
//        !parseInt(argv[5], patchY) ||
//        !parseInt(argv[6], patchSize) ||
//        !parseInt(argv[7], minDisp) ||
//        !parseInt(argv[8], maxDisp) ||
//        !parseInt(argv[9], iterations) ||
//        !parseInt(argv[10], runPost))
//    {
//        cerr << "Invalid integer argument." << endl;
//        return 3;
//    }
//
//    if (!createDirectoryRecursive(outDir))
//    {
//        cerr << "Failed to create output directory: " << outDir << endl;
//        return 4;
//    }
//
//    string jsonPath = joinPath(outDir, "result.json");
//
//    Mat left = imread(leftPath, IMREAD_COLOR);
//    Mat right = imread(rightPath, IMREAD_COLOR);
//
//    PatchMatchWebResult result;
//    string errorMessage;
//
//    if (left.empty() || right.empty())
//    {
//        writeJsonResult(jsonPath, false, "Failed to load input images.", result);
//        return 5;
//    }
//
//    PatchMatchWebParameters params;
//    params.useCenterCrop = false;
//    params.patchX = patchX;
//    params.patchY = patchY;
//    params.patchSize = patchSize;
//    params.minDisparity = minDisp;
//    params.maxDisparity = maxDisp;
//    params.iterations = iterations;
//    params.initialMaxDeltaZ = -1.0f;
//    params.initialMaxDeltaN = 1.0f;
//    params.refinementEndDeltaZ = 0.1f;
//    params.randomSeed = 12345u;
//    params.alpha = 0.9f;
//    params.tauColor = 10.0f;
//    params.tauGradient = 2.0f;
//    params.gamma = 10.0f;
//    params.windowRadius = 17;
//    params.outOfRangePenalty = 120.0f;
//    params.leftRightThreshold = 1;
//    params.medianWindowRadius = -1;
//    params.filterInvalidOnly = true;
//    params.runPostProcess = (runPost != 0);
//
//    bool ok = runPatchMatchOnPatch(left, right, params, result, errorMessage);
//    if (!ok)
//    {
//        writeJsonResult(jsonPath, false, errorMessage, result);
//        return 6;
//    }
//
//    if (!saveArtifacts(outDir, result))
//    {
//        writeJsonResult(jsonPath, false, "Failed to save one or more output images.", result);
//        return 7;
//    }
//
//    if (!writeJsonResult(jsonPath, true, "OK", result))
//    {
//        cerr << "Failed to write result.json" << endl;
//        return 8;
//    }
//
//    return 0;
//}