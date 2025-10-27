/**
* This file is part of ORB-SLAM3
*
* Copyright (C) 2017-2021 Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
* Copyright (C) 2014-2016 Raúl Mur-Artal, José M.M. Montiel and Juan D. Tardós, University of Zaragoza.
*
* ORB-SLAM3 is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
* License as published by the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM3 is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
* the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License along with ORB-SLAM3.
* If not, see <http://www.gnu.org/licenses/>.
*/


#include "Tracking.h"

#include "ORBmatcher.h"
#include "FrameDrawer.h"
#include "Converter.h"
#include "G2oTypes.h"
#include "Optimizer.h"
#include "Pinhole.h"
#include "KannalaBrandt8.h"
#include "MLPnPsolver.h"
#include "GeometricTools.h"
#include "tools/utils.h"

#include <iostream>

#include <string>
#include <filesystem>
#include <mutex>
#include <chrono>


using namespace std;

namespace ORB_SLAM3
{

Sophus::SE3f Tracking::GrabImageRGBD(const cv::Mat &imRGB,const cv::Mat &imD, const double &timestamp, string filename)
{   
    // std::cout<<"thr grabimagergbd"<<endl;
    mImGray = imRGB;
    cv::Mat imDepth = imD;

    if(mImGray.channels()==3)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGB2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGR2GRAY);
    }
    else if(mImGray.channels()==4)
    {
        if(mbRGB)
            cvtColor(mImGray,mImGray,cv::COLOR_RGBA2GRAY);
        else
            cvtColor(mImGray,mImGray,cv::COLOR_BGRA2GRAY);
    }

    if((fabs(mDepthMapFactor-1.0f)>1e-5) || imDepth.type()!=CV_32F)
        imDepth.convertTo(imDepth,CV_32F,mDepthMapFactor);

    cv::Mat mImDepth = GetDepth(imRGB,vTimeStamps,vDepths);
    SaveDepth(mImDepth);

    while(true)
    {   
        cv::Mat outputYOLO = GetOutput(imRGB,vTimeStamps2,vMasks);
        // 创建膨胀核（10x10矩形）
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(10, 10));

        // 对掩码进行膨胀操作
        cv::Mat dilatedMask;
        cv::dilate(outputYOLO, dilatedMask, kernel);

        mImMask = dilatedMask;
        SaveMask(mImMask);
        break;
    }

    if(cv::countNonZero(mImMask)!=0 || cv::countNonZero(mImMaskLastKey)!=0) mpORBextractorTmp = mpORBextractorDyna;
    else mpORBextractorTmp = mpORBextractorLeft;

    if (mSensor == System::RGBD)
        mCurrentFrame = Frame(mImGray,imDepth,mImMask,timestamp,mpORBextractorTmp,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera);
    else if(mSensor == System::IMU_RGBD)
        mCurrentFrame = Frame(mImGray,imDepth,mImMask,timestamp,mpORBextractorTmp,mpORBVocabulary,mK,mDistCoef,mbf,mThDepth,mpCamera,&mLastFrame,*mpImuCalib);






    mCurrentFrame.mNameFile = filename;
    mCurrentFrame.mnDataset = mnNumDataset;

#ifdef REGISTER_TIMES
    vdORBExtract_ms.push_back(mCurrentFrame.mTimeORB_Ext);
#endif

    Track();
    mFrameNum++;

    return mCurrentFrame.GetPose();
}


//self add
cv::Mat Tracking::GetDepth(const cv::Mat& imRGB, std::vector<double>& vTimeStamps, 
    std::vector<cv::Mat>& vDepths)
{   
    if (!mbDepthInitialized) {
        mpDepthAnything = std::make_shared<DepthAnything>();
        NVLogger logger;
        mpDepthAnything->init("./Thirdparty/DepthAnythingV2/models/depth_anything_v2_vits.engine", logger);
        mbDepthInitialized = true;
        std::cout << Utils::COLOR::CYAN << "DepthAnything initialized." << Utils::COLOR::RESET << std::endl;
        cout<<"shift: " << shift <<" scale:  "<< scale<< endl;
    }

    // ================ 核心推理环节 =================
    // Predict depth for each image
    // 1. 读取RGB图
    cv::Mat img = imRGB.clone();
    if (img.empty()) { throw std::runtime_error("Failed to load image"); }
    CV_Assert(img.type() == CV_8UC3 && "Image must be a 3-channel RGB image");

    // 2. DepthAnything 推理
    double t1 = cv::getTickCount();
    cv::Mat depth = mpDepthAnything->predict(img);      // <--- 这里调用推理
    if (depth.empty()) { throw std::runtime_error("Depth prediction failed for image"); }
    double t2 = cv::getTickCount();
    double time_taken = (t2 - t1) / cv::getTickFrequency();

    //const float shift = 0.064766f,scale = 0.193035f, eps = 1e-6f;
    cv::Mat mImDepth2 = 1.0/ (shift + scale * depth +eps);


    return mImDepth2;
}

void Tracking::SaveDepth(const cv::Mat& depth)
{
    // 保存
    std::string debug_dir = "/home/yinloonga/Documents/0904/formar_ORB/Depth";
    std::filesystem::create_directories(debug_dir);
    // std::string png_name = rgb_paths[i].filename().string();
    std::string save_path = debug_dir + "frame" + std::to_string(mFrameNum) + ".tif" ;
    //(fs::path(dir_save) / png_name).string();
    cv::imwrite(save_path, depth); 

    //std::cout << Utils::COLOR::GREEN << "Segmentation masks saved to " << save_path << Utils::COLOR::RESET << std::endl;
}

//self add
cv::Mat Tracking::GetOutput(const cv::Mat& imRGB, std::vector<double>& vTimeStamps, 
    std::vector<cv::Mat>& vMasks)
{   
    if (!mbYOLOInitialized) {
        mpYOLOSeg = std::make_shared<YOLOSeg>();
        mpYOLOSeg->init("./Thirdparty/YOLO11/models/yolo11s-seg-trans.engine");
        mbYOLOInitialized = true;
        std::cout << Utils::COLOR::CYAN << "YOLOV11 Segmentation initialized." << Utils::COLOR::RESET << std::endl;
    }
    // ================ 核心推理环节 =================
    // YOLOV11 Segmentation推理
    auto t1 = std::chrono::high_resolution_clock::now();
    std::vector<OutputSeg> output_segs = mpYOLOSeg->infer(imRGB);   // <--- 这里调用推理
    // 保存Mask
    cv::Mat mask = cv::Mat::zeros(imRGB.size(), CV_8UC1);
    for (const auto& seg : output_segs) {
        cv::Rect bbox = seg.box & cv::Rect(0, 0, imRGB.cols, imRGB.rows);
        mask(bbox).setTo(1, seg.mask);
    }

    auto t2 = std::chrono::high_resolution_clock::now();
    double time_taken = std::chrono::duration<double, std::milli>(t2 - t1).count();
    // vTimeStamps.push_back(time_taken);
    // vMasks.push_back(mask.clone());

    return mask;
}

void Tracking::SaveMask(const cv::Mat& mask)
{
    // 保存分割掩码
    std::string debug_dir = "/home/yinloonga/Documents/0904/ORB/yolo/";
    std::filesystem::create_directories(debug_dir);
    // std::string png_name = rgb_paths[i].filename().string();
    std::string save_path = debug_dir + "frame" + std::to_string(mFrameNum) + "_yolo_mask.png";
    //(fs::path(dir_save) / png_name).string();
    cv::imwrite(save_path, mask * 255); // 保存为二值图像

    //std::cout << Utils::COLOR::GREEN << "Segmentation masks saved to " << save_path << Utils::COLOR::RESET << std::endl;
}


} //namespace ORB_SLAM
