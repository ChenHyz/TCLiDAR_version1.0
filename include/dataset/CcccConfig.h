#ifndef TOSEG_H
#define TOSEG_H

#define ROAD

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <boost/filesystem.hpp>
#include <Eigen/Dense>
#include <iostream>
#include <regex>

static int result_cnt = 0;
#ifdef ROAD
std::string FOLDER = "../my_data/";  // Dataset
std::string SAVE_FOLDER = "../seg_results/";
// ROI setting
double XMIN = -8.0;
double XMAX = 8.0;
double YMIN = -8.0;
double YMAX = 20.0;
double ZMIN = -2.0;
double ZMAX = 3.0;
int EDGE_LEN = 0;
int EDGE_WID = 0;
// Segmentation Param Config
double DOWNSIZE = 0.8;
double DISTANCE = 0.05;
double DISTANCE_NEG = 0.15;
double NORMAL_ANGLE = 0;
double CUR_MAX = 0.02;
double G = 0.2;
double H = ZMAX;
int M = static_cast<int>((XMAX - XMIN) / DOWNSIZE)+1;
int N = static_cast<int>((YMAX - YMIN) / DOWNSIZE)+1;

// ERROR Tolerance Config
double X_TOL = 0.01;
#endif


struct Segmentation {
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    std::vector<double> dist;
    std::vector<int> indices;
    int seg;
};


class Metrics {
public:
    Metrics() : t_seg(0.0), t_cluster(0.0), t_detect(0.0), t_total(0.0) {}

    double t_seg;      // 分割耗时
    double t_cluster;  // 聚类耗时
    double t_detect;   // 识别耗时
    double t_total;    // 总算法耗时
};



bool customSort(const std::string& a, const std::string& b) {
    std::regex regex("([a-zA-Z0-9]+)-(\\d+)\\.pcd");
    std::smatch match_a, match_b;

    bool found_a = std::regex_search(a, match_a, regex);
    bool found_b = std::regex_search(b, match_b, regex);

    if (found_a && found_b) {
        std::string prefix_a = match_a[1].str();
        std::string prefix_b = match_b[1].str();

        int num_a = std::stoi(match_a[2].str());
        int num_b = std::stoi(match_b[2].str());

        if (prefix_a != prefix_b) {
            return prefix_a < prefix_b;
        } else {
            return num_a < num_b;
        }
    }

    return a < b;
}

void loadPcdFilesFromFolder(const std::string& folder_path, std::vector<std::string>& paths) {
    boost::filesystem::path dir(folder_path);
    if (!boost::filesystem::exists(dir) || !boost::filesystem::is_directory(dir)) {
        std::cerr << "Provided path is not a valid directory!" << std::endl;
        return;
    }

    boost::filesystem::directory_iterator end_iter;
    for (boost::filesystem::directory_iterator dir_iter(dir); dir_iter != end_iter; ++dir_iter) {
        if (boost::filesystem::is_directory(dir_iter->status())) {
            loadPcdFilesFromFolder(dir_iter->path().string(), paths);
        } else if (boost::filesystem::is_regular_file(dir_iter->status())) {
            std::string file_path = dir_iter->path().string();
            if (file_path.substr(file_path.find_last_of(".") + 1) == "pcd") {
                paths.push_back(file_path);
                std::cout << "Found .pcd file: " << file_path << std::endl;
            }
        }
    }

    std::sort(paths.begin(), paths.end(), customSort);
}


void preprocessPointCloud(std::string path, pcl::PointCloud<PointType>::Ptr& cloud) {
    std::cout << "Loading raw pcd: " << path << std::endl;
    

    // 体素滤波 
    std::cout << "Original points: " << cloud->size() << std::endl;
    
    pcl::VoxelGrid<PointType> vg;
    vg.setInputCloud(cloud);
    vg.setLeafSize(0.05f, 0.05f, 0.05f); 
    
    pcl::PointCloud<PointType>::Ptr cloud_filtered(new pcl::PointCloud<PointType>);
    vg.filter(*cloud_filtered);
    
    *cloud = *cloud_filtered; // 替换原始点云
    std::cout << "Filtered points (Voxel 0.05m): " << cloud->size() << std::endl;
    // size_t pos = path.find(".pcd");
    // if (pos != std::string::npos) {
    //     path.replace(pos, 4, ".txt");
    // } else {
    //     std::cerr << "load file error" << std::endl;
    //     return;
    // }

    // Eigen::Matrix4f pose_matrix = Eigen::Matrix4f::Identity();

    // std::ifstream file(path);
    // if (!file) {
    //     std::cerr << "fail to load file: " << path << std::endl;
    //     return;
    // }

    // for (int i = 0; i < 4; ++i) {
    //     for (int j = 0; j < 4; ++j) {
    //         file >> pose_matrix(i, j);
    //     }
    // }

    // file.close();

    // Eigen::Affine3f transform(Eigen::Translation3f(pose_matrix.block<3, 1>(0, 3)) *
    //                           Eigen::Matrix3f(pose_matrix.block<3, 3>(0, 0)));

    // pcl::transformPointCloud(*cloud, *cloud, transform);
    std::cout << "Loading raw pcd: " << path << std::endl;
}



void writeSegPCD(const std::string cloud_path, const pcl::PointCloud<PointType>::Ptr& cloud, std::vector<int>& indices_raw, std::vector<int>& indices_raw_neg, const Segmentation& seg_pos, const Segmentation& seg_neg, const Segmentation& seg_road) {
    std::vector<bool> if_repeated(cloud->points.size(), false);

    pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud_seg(new pcl::PointCloud<pcl::PointXYZRGB>);

    cloud_seg->resize(cloud->points.size());
    for (size_t i = 0; i < cloud->points.size(); ++i) {
        cloud_seg->points[i].x = cloud->points[i].x;
        cloud_seg->points[i].y = cloud->points[i].y;
        cloud_seg->points[i].z = cloud->points[i].z;
        cloud_seg->points[i].r = 237;
        cloud_seg->points[i].g = 29;
        cloud_seg->points[i].b = 33;
    }

    for (size_t k = 0; k < seg_road.indices.size(); ++k) {
        int index = indices_raw[seg_road.indices[k]];
        if (if_repeated[index]){
            continue;
        } else {
            if_repeated[index] = true;
        }

        cloud_seg->points[index].r = 150;
        cloud_seg->points[index].g = 255;
        cloud_seg->points[index].b = 10;
    }

    for (size_t k = 0; k < seg_neg.indices.size(); ++k) {
        int index = indices_raw[seg_neg.indices[k]];
        if (if_repeated[index]){
            continue;
        } else {
            if_repeated[index] = true;
        }
        cloud_seg->points[index].r = 68;
        cloud_seg->points[index].g = 114;
        cloud_seg->points[index].b = 255;
    }

    for (size_t k = 0; k < seg_pos.indices.size(); ++k) {
        int index = indices_raw[seg_pos.indices[k]];
        if (if_repeated[index]){
            continue;
        } else {
            if_repeated[index] = true;
        }
        cloud_seg->points[index].r = 237;
        cloud_seg->points[index].g = 29;
        cloud_seg->points[index].b = 33;
    }

    boost::filesystem::path p(cloud_path);
    std::string cloud_name = p.stem().string();

    size_t pos = cloud_name.find("raw");
    if (pos != std::string::npos) {
        cloud_name.replace(pos, 3, "seg");
    }

    std::string save_path = SAVE_FOLDER + "seg_" + std::to_string(result_cnt) + ".pcd";
    result_cnt++;

    std::cout << "save pcd:  " << save_path << std::endl << std::endl;
    pcl::io::savePCDFile(save_path, *cloud_seg);
}

void evalTime(const std::vector<Metrics>& result_stack) {
    if (result_stack.empty()) return;

    double sum_seg = 0.0, sum_cluster = 0.0, sum_detect = 0.0, sum_total = 0.0;

    for (const auto& result : result_stack) {
        sum_seg += result.t_seg;
        sum_cluster += result.t_cluster;
        sum_detect += result.t_detect;
        sum_total += result.t_total;
    }

    size_t n = result_stack.size();

    std::cout << "\n================ SPEND TIME EVALUATION ================" << std::endl;
    std::cout << "Processed Frames: " << n << std::endl;
    std::cout << "Avg Segmentation Time: " << std::fixed << std::setprecision(3) << (sum_seg / n) * 1000 << " ms (" << (sum_seg / n) << " s)" << std::endl;
    std::cout << "Avg Clustering Time:   " << std::fixed << std::setprecision(3) << (sum_cluster / n) * 1000 << " ms (" << (sum_cluster / n) << " s)" << std::endl;
    std::cout << "Avg Detection Time:    " << std::fixed << std::setprecision(3) << (sum_detect / n) * 1000 << " ms (" << (sum_detect / n) << " s)" << std::endl;
    std::cout << "--------------------------------------------------------" << std::endl;
    std::cout << "Avg TOTAL ALGO Time:   " << std::fixed << std::setprecision(3) << (sum_total / n) * 1000 << " ms (" << (sum_total / n) << " s)" << std::endl;
    std::cout << "========================================================" << std::endl;
}

#endif //TOSEG_H
