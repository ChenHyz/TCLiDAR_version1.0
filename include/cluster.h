#ifndef CLUSTER_H
#define CLUSTER_H

#include "utils.h"
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/extract_clusters.h>

// =================================================================================
// 聚类参数配置结构体
// =================================================================================
struct ClusterParams {
    double cluster_tolerance = 0.30; // 聚类容差 
    int min_cluster_size = 10;       // 最小点数 
    int max_cluster_size = 5000;     // 最大点数 
};

// 全局参数实例
static ClusterParams g_cluster_params;

// =================================================================================
// 聚类结果结构体 
// =================================================================================
struct Cluster {
    int id;                                 // 聚类ID
    pcl::PointCloud<PointType>::Ptr cloud;  // 该聚类包含的点云

    Eigen::Vector3f center = Eigen::Vector3f::Zero();
    Eigen::Vector3f length_vec;  // 主轴方向 


    //  OBB 包围框属性
    Eigen::Matrix3f rot_mat = Eigen::Matrix3f::Identity();     // 旋转矩阵，决定盒子的姿态
    Eigen::Vector3f obb_center = Eigen::Vector3f::Zero();  // OBB 的几何中心 
    Eigen::Vector3f dimensions = Eigen::Vector3f::Zero();  // OBB 尺寸 

    bool is_cone;                // 是否被识别为交通锥
    std::string type;            // 类型描述: Unknown, Standing Cone, Lying Cone, Wall

    // 四棱锥包围框属性
    Eigen::Vector3f viz_apex = Eigen::Vector3f::Zero();    // 棱锥顶点
    std::vector<Eigen::Vector3f> viz_base_corners; // 底面4个角点


    Cluster() : cloud(new pcl::PointCloud<PointType>), is_cone(false), type("Unknown") {}
};

// =================================================================================
// 核心聚类函数
// =================================================================================
void clusterObstacles(const pcl::PointCloud<PointType>::Ptr& cloud_full,
    const Segmentation& seg_pos,
    std::vector<Cluster>& clusters_out) {

    clusters_out.clear();

    // 1: 提取障碍物点云
    // 从完整的裁剪点云中，只提取被分割后标记为红色的点
    pcl::PointCloud<PointType>::Ptr cloud_obstacles(new pcl::PointCloud<PointType>);

    for (int idx : seg_pos.indices) {
        cloud_obstacles->push_back(cloud_full->points[idx]);
    }

    if (cloud_obstacles->empty()) {
        std::cout << "[Cluster] No obstacle points to cluster." << std::endl;
        return;
    }

    // 2: 建立KdTree
    pcl::search::KdTree<PointType>::Ptr tree(new pcl::search::KdTree<PointType>);
    tree->setInputCloud(cloud_obstacles);

    // 3: 执行欧式聚类
    std::vector<pcl::PointIndices> cluster_indices;
    pcl::EuclideanClusterExtraction<PointType> ec;
    ec.setClusterTolerance(g_cluster_params.cluster_tolerance);
    ec.setMinClusterSize(g_cluster_params.min_cluster_size);
    ec.setMaxClusterSize(g_cluster_params.max_cluster_size);
    ec.setSearchMethod(tree);
    ec.setInputCloud(cloud_obstacles);
    ec.extract(cluster_indices);

    // 4: 封装结果
    int cluster_id = 0;
    for (const auto& indices : cluster_indices) {
        Cluster new_cluster;
        new_cluster.id = cluster_id++;

        // 将当前簇的点提取到 new_cluster.cloud 中
        for (const auto& idx : indices.indices) {
            new_cluster.cloud->push_back((*cloud_obstacles)[idx]);
        }

        new_cluster.cloud->width = new_cluster.cloud->points.size();
        new_cluster.cloud->height = 1;
        new_cluster.cloud->is_dense = true;

        clusters_out.push_back(new_cluster);
    }

    std::cout << "[Cluster] Found " << clusters_out.size() << " obstacles." << std::endl;
}

// =================================================================================
//将聚类结果保存为不同颜色的PCD(Debug用)
// =================================================================================
void saveClusterVis(const std::string& path_prefix, const std::vector<Cluster>& clusters) {
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud_vis(new pcl::PointCloud<pcl::PointXYZRGB>);

    // 预定义一些颜色表
    std::vector<std::vector<int>> color_palette = {
        {255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 0}, {0, 255, 255}, {255, 0, 255},
        {128, 0, 0}, {0, 128, 0}, {0, 0, 128}, {128, 128, 0}, {0, 128, 128}, {128, 0, 128}
    };

    for (const auto& cluster : clusters) {
        int color_idx = cluster.id % color_palette.size();
        int r = color_palette[color_idx][0];
        int g = color_palette[color_idx][1];
        int b = color_palette[color_idx][2];

        for (const auto& p : cluster.cloud->points) {
            pcl::PointXYZRGB p_vis;
            p_vis.x = p.x; p_vis.y = p.y; p_vis.z = p.z;
            p_vis.r = r; p_vis.g = g; p_vis.b = b;
            cloud_vis->push_back(p_vis);
        }
    }

    std::string save_path =  "../debug_cluster/debug_cluster_"  + std::to_string(result_cnt-1) + ".pcd";
    pcl::io::savePCDFileASCII(save_path, *cloud_vis);
    std::cout << "[Cluster] Saved visualization to " << save_path << std::endl;
}

#endif // CLUSTER_H