#include "utils.h"
#include "segmentation.h"
#include "visualizatioin.h"
#include <iostream>
#include <cstdint>  // For uint32_t
#include <fstream>
#include <pcl/filters/voxel_grid.h>
#include <boost/filesystem.hpp> // 确保包含这个头文件
#include "cluster.h"
#include "detection.h"


// 辅助函数：去文件夹里找下一个可用的序号
int getNextIndex(std::string folder_path, std::string prefix) {
    int max_id = -1; // 如果没文件，就从 0 开始
    boost::filesystem::path dir(folder_path);

    // 如果文件夹不存在，直接返回 0 
    if (!boost::filesystem::exists(dir)) return 0;

    // 遍历文件夹
    for (boost::filesystem::directory_iterator itr(dir); itr != boost::filesystem::directory_iterator(); ++itr) {
        if (boost::filesystem::is_regular_file(itr->status())) {
            std::string filename = itr->path().filename().string();

            if (filename.find(prefix) == 0 && filename.find(".pcd") != std::string::npos) {
                try {
                    std::string num_part = filename.substr(prefix.length());
                    num_part = num_part.substr(0, num_part.find(".pcd"));

                    int id = std::stoi(num_part);
                    if (id > max_id) max_id = id;
                }
                catch (...) {

                }
            }
        }
    }
    // 返回最大序号 + 1
    return max_id + 1;
}

static int debug_cnt = 0;

void mainProcessingModule(const std::string cloud_path, pcl::PointCloud<PointType>::Ptr& cloud_raw, const std::vector<uint16_t>& label_gt, std::vector<Metrics>& result_stack, std::vector<double>& initial_guess, const int& frame_num) {
    // 初始化 Metrics 对象
    Metrics current_metric;


    pcl::PointCloud<PointType>::Ptr cloud_safe(new pcl::PointCloud<PointType>);
    double EPS = 0.01; // 安全缝隙

    // 打印一下当前的过滤范围，方便调试
    std::cout << "DEBUG: Filtering points outside:" 
              << " X[" << XMIN << "," << XMAX << "]"
              << " Y[" << YMIN << "," << YMAX << "]"
              << " Z[" << ZMIN << "," << ZMAX << "]" << std::endl;

    for (const auto& point : cloud_raw->points) {
        if (point.x > (XMIN + EPS) && point.x < (XMAX - EPS) &&
            point.y > (YMIN + EPS) && point.y < (YMAX - EPS) &&
            point.z > (ZMIN + EPS) && point.z < (ZMAX - EPS)) { 
            
            cloud_safe->points.push_back(point);
        }
    }

    if (cloud_safe->points.empty()) {
        std::cerr << "ERROR: All points were filtered out! Please check your XYZ Range in TOSeg.h" << std::endl;
        return; 
    }

    // 替换原始点云
    cloud_safe->width = cloud_safe->points.size();
    cloud_safe->height = 1;
    cloud_safe->is_dense = true;
    *cloud_raw = *cloud_safe; 
    std::cout << "Safety Filter applied! Points remaining: " << cloud_raw->points.size() << std::endl;
	
	
	
	
	/* #########################################################################
    1. reading frames
    ######################################################################### */
    pcl::PointCloud<PointType>::Ptr cloud_input(new pcl::PointCloud<PointType>(*cloud_raw));
    //visualizePointCloud(cloud_raw);

    std::cout << "Processing frame #" << frame_num << std::endl;
    //double start = recordCurrentTime("Begin!");  
    //分割开始计时
    auto t_seg_start = std::chrono::high_resolution_clock::now();

    /* #########################################################################
    2. cropping & denoising
    ######################################################################### */
    std::vector<int> indices_raw, indices_raw_neg;
    cropPointCloud(cloud_raw, indices_raw, indices_raw_neg);

    //visualizePointCloud(cloud_raw);

    /* #########################################################################
    3. segmentation
    ######################################################################### */
    printCurrentTime("Begin segmentation!");
    pcl::PointCloud<PointType>::Ptr cloud_model(new pcl::PointCloud<PointType>);
    std::vector<std::vector<pcl::PointIndices::Ptr>> lattice_indices_stack(M, std::vector<pcl::PointIndices::Ptr>(N));

    cloud_model = getGroundHeight(cloud_raw, lattice_indices_stack);
    //printCurrentTime("Initialization success!"); 

    refineGroundHeight(cloud_model, initial_guess);


    ////画出算法认为的地面在哪里
    //std::string debug_ground_path = "../debug_ground/debug_ground_" + std::to_string(debug_cnt) + ".pcd";
    //std::cout << "DEBUG: Saving Ground Model to " << debug_ground_path << std::endl;
    //pcl::io::savePCDFileASCII(debug_ground_path, *cloud_model);
    //debug_cnt++;

    Segmentation seg_pos, seg_neg, seg_road;
    getSegmentation(cloud_raw, lattice_indices_stack, cloud_model, seg_pos, seg_neg, seg_road);

    //分割结束计时
    auto t_seg_end = std::chrono::high_resolution_clock::now();
    current_metric.t_seg = std::chrono::duration<double>(t_seg_end - t_seg_start).count();

    writeSegPCD(cloud_path, cloud_input, indices_raw, indices_raw_neg, seg_pos, seg_neg, seg_road);


    /* #########################################################################
    4. cluster obstacle & detection
    ######################################################################### */
    // 只有当有障碍物点被分割出来时，才进行聚类
    if (!seg_pos.indices.empty()) {
        //  聚类计时开始 
        auto t_cluster_start = std::chrono::high_resolution_clock::now();
        std::cout << "Starting Clustering..." << std::endl;
        std::vector<Cluster> clusters;

        // 执行欧式聚类
        // cloud_raw: 当前帧的完整点云 (经过裁剪和预处理)
        // seg_pos: 分割模块输出的障碍物索引 (红色点)
        clusterObstacles(cloud_raw, seg_pos, clusters);

        // 聚类计时结束
        auto t_cluster_end = std::chrono::high_resolution_clock::now();
        current_metric.t_cluster = std::chrono::duration<double>(t_cluster_end - t_cluster_start).count();


        //// 保存聚类可视化结果到 debug_cluster 文件夹，用于调试
        // saveClusterVis(cloud_path, clusters); 



        // 识别开始计时
        auto t_detect_start = std::chrono::high_resolution_clock::now();
        // 识别
        detectCones(clusters);
        // 识别计时结束
        auto t_detect_end = std::chrono::high_resolution_clock::now();
        current_metric.t_detect = std::chrono::duration<double>(t_detect_end - t_detect_start).count();
        // 保存识别出的交通锥
        saveDetectionVis(cloud_path, cloud_raw, seg_road, seg_neg, seg_pos, clusters);
        // 打印识别结果详情 (Debug用)
        std::cout << "--- Detection Debug Report ---" << std::endl;
        for (const auto& c : clusters) {
            std::cout << "  [Cluster " << c.id << "] "
                << "Type: " << std::setw(15) << std::left << c.type
                << " | Size(Points): " << c.cloud->size()
                << " | L=" << std::fixed << std::setprecision(3) << c.dimensions[0]
                << " W=" << c.dimensions[1]
                << " H=" << c.dimensions[2]
                << " | IsCone: " << (c.is_cone ? "YES" : "NO") << std::endl;
        }
        std::cout << "------------------------------" << std::endl;
    }
    else {
        std::cout << "No obstacles detected, skipping clustering." << std::endl;
        current_metric.t_cluster = 0;
        current_metric.t_detect = 0;
    }
    // 计算总时间
    current_metric.t_total = current_metric.t_seg + current_metric.t_cluster + current_metric.t_detect;

    // 打印当前帧耗时统计
    std::cout << ">>> Frame Performance: Seg=" << std::fixed << std::setprecision(3) << current_metric.t_seg * 1000 << "ms"
        << ", Cluster=" << current_metric.t_cluster * 1000 << "ms"
        << ", Detect=" << current_metric.t_detect * 1000 << "ms"
        << " | TOTAL=" << current_metric.t_total * 1000 << "ms <<<" << std::endl;



    result_stack.push_back(current_metric);
    //visualizeSegmentation(seg_pos, seg_neg, seg_road);


}


void eval_TOSeg() {
	//check_grid_quantity 
	std::cout << "\n========== PARAMETER CHECK ==========" << std::endl;
    std::cout << "X Range: [" << XMIN << ", " << XMAX << "]" << std::endl;
    std::cout << "Y Range: [" << YMIN << ", " << YMAX << "]" << std::endl;
    std::cout << "DOWNSIZE: " << DOWNSIZE << std::endl;
    std::cout << "Grid Dimensions (M x N): " << M << " x " << N << std::endl;
    std::cout << "Total Cells: " << M * N << std::endl;
	
	
    // 初始化Debug地面的计数器 (扫描 ../debug 文件夹)
    debug_cnt = getNextIndex("../debug/", "debug_ground_");
    std::cout << "Auto-Init Debug Count: " << debug_cnt << std::endl;

    //初始化分割结果的计数器 (扫描 ../results 文件夹)
    result_cnt = getNextIndex(SAVE_FOLDER, "seg_");
    std::cout << "Auto-Init Result Count: " << result_cnt << std::endl;

	
    // initialize
    pcl::PointCloud<PointType>::Ptr cloud_raw(new pcl::PointCloud<PointType>());
    std::vector<uint16_t> label_gt;
    std::vector<Metrics> result_stack;
    std::vector<double> initial_guess;
    global_init();

    std::vector<std::string> file_paths;
    loadPcdFilesFromFolder(FOLDER, file_paths);
    for (int i = 0; i < file_paths.size(); ++i) {
        std::string cloud_path = file_paths[i];
        std::cout << "Reading cloud: " << cloud_path << std::endl;

        // read pcd
        if (pcl::io::loadPCDFile<PointType>(cloud_path, *cloud_raw) == -1) {
            PCL_ERROR("Couldn't read the PCD file\n");
        }
        
        preprocessPointCloud(cloud_path ,cloud_raw);
        // processing
        mainProcessingModule(cloud_path, cloud_raw, label_gt, result_stack, initial_guess, i);
    }
    std::cout << "###############################################################" << std::endl;
    evalTime(result_stack);
    std::cout << "###############################################################" << std::endl;
}

int main(int argc, char** argv) {
    eval_TOSeg();
    return 0;
}
