#ifndef DETECTION_H
#define DETECTION_H

#include "utils.h"
#include "cluster.h"
#include <pcl/common/pca.h>
#include <pcl/common/common.h>
#include <sys/stat.h>
#include <algorithm>
#include <limits>
#include <pcl/filters/statistical_outlier_removal.h> // 统计滤波头文件
#include <sys/stat.h> // 用于创建文件夹
#include <algorithm>  

// =================================================================================
// 识别参数配置
// =================================================================================
struct DetectParams {
    // --- 倒伏交通锥参数 ---
    double lying_min_len = 0.30;  // 最小长度
    double lying_max_len = 1.2;
    double lying_max_wid = 0.6;
    double lying_ratio = 1.2;
    double lying_max_h = 0.45;

    // --- 直立交通锥参数 ---
    double stand_min_h = 0.45;
    double stand_max_h = 1.2;
    double stand_max_dia = 0.6;

    // --- 投影三角形判定参数 ---
    double taper_ratio = 1.3;    // 收敛比率: 底部宽度 / 顶部宽度 > 1.3 视为三角形
    double min_points_proj = 5;  // 投影所需的最小点数

    // --- 尺寸过滤 ---
    double cone_max_len = 1.2;
    double cone_max_dia = 0.8;
    int cone_max_points = 100;

    // --- 去噪参数 ---
    int sor_mean_k = 10;       // 统计滤波：计算周围多少个点
    double sor_std_dev = 1.0;  // 统计滤波：标准差倍数 
};

static DetectParams g_detect_params;

inline void ensureDirectoryExists(const std::string& dir) {
    struct stat info;
    if (stat(dir.c_str(), &info) != 0) {
        mkdir(dir.c_str(), 0777);
    }
}

inline void computeClusterAABB(
    const Cluster& cluster,
    Eigen::Vector3f& aabb_min,
    Eigen::Vector3f& aabb_max) {

    if (cluster.cloud && !cluster.cloud->empty()) {
        PointType min_pt, max_pt;
        pcl::getMinMax3D(*cluster.cloud, min_pt, max_pt);
        aabb_min = Eigen::Vector3f(min_pt.x, min_pt.y, min_pt.z);
        aabb_max = Eigen::Vector3f(max_pt.x, max_pt.y, max_pt.z);
        return;
    }

    const Eigen::Vector3f half_dims = cluster.dimensions.cwiseMax(0.0f) * 0.5f;
    const Eigen::Matrix3f abs_rot = cluster.rot_mat.cwiseAbs();
    const Eigen::Vector3f world_half_extents = abs_rot * half_dims;

    aabb_min = cluster.obb_center - world_half_extents;
    aabb_max = cluster.obb_center + world_half_extents;
}

inline void saveDetectionMetadata(
    const std::string& cloud_path,
    const std::vector<Cluster>& clusters) {

    const std::string dir = "../det_results/";
    ensureDirectoryExists(dir);

    const int result_id = result_cnt - 1;
    const boost::filesystem::path cloud_fs_path(cloud_path);
    const std::string source_file = cloud_fs_path.filename().string();
    const std::string source_stem = cloud_fs_path.stem().string();
    const std::string filename = dir + "detect_" + std::to_string(result_id) + ".json";

    std::ofstream os(filename);
    if (!os.is_open()) {
        std::cerr << "[Detection] Failed to save metadata to " << filename << std::endl;
        return;
    }

    int cone_count = 0;
    for (const auto& cluster : clusters) {
        if (cluster.is_cone) {
            cone_count++;
        }
    }

    os << "{\n";
    os << "  \"result_id\": " << result_id << ",\n";
    os << "  \"source_file\": \"" << source_file << "\",\n";
    os << "  \"source_stem\": \"" << source_stem << "\",\n";
    os << "  \"cone_predictions\": [\n";

    bool first_cone = true;
    for (const auto& cluster : clusters) {
        if (!cluster.is_cone) {
            continue;
        }

        Eigen::Vector3f aabb_min = Eigen::Vector3f::Zero();
        Eigen::Vector3f aabb_max = Eigen::Vector3f::Zero();
        computeClusterAABB(cluster, aabb_min, aabb_max);

        if (!first_cone) {
            os << ",\n";
        }
        first_cone = false;

        os << "    {\n";
        os << "      \"cluster_id\": " << cluster.id << ",\n";
        os << "      \"type\": \"" << cluster.type << "\",\n";
        os << "      \"center\": [" << cluster.obb_center.x() << ", " << cluster.obb_center.y() << ", " << cluster.obb_center.z() << "],\n";
        os << "      \"dimensions\": [" << cluster.dimensions.x() << ", " << cluster.dimensions.y() << ", " << cluster.dimensions.z() << "],\n";
        os << "      \"aabb_min\": [" << aabb_min.x() << ", " << aabb_min.y() << ", " << aabb_min.z() << "],\n";
        os << "      \"aabb_max\": [" << aabb_max.x() << ", " << aabb_max.y() << ", " << aabb_max.z() << "]\n";
        os << "    }";
    }

    os << "\n  ],\n";
    os << "  \"num_cones\": " << cone_count << "\n";
    os << "}\n";
    std::cout << "[Detection] Saved metadata to " << filename << std::endl;
}

// =================================================================================
// 辅助工具：保存投影可视化结果
// =================================================================================
void saveProjectionPCD(const pcl::PointCloud<pcl::PointXYZ>::Ptr& proj_cloud,
    int cluster_id,
    const std::string& view_name) {

    // 1. 确保文件夹存在 
    std::string dir = "../prj_results/";
    ensureDirectoryExists(dir);

    // 2. 转回 3D 点云以便 CloudCompare 查看
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud_save(new pcl::PointCloud<pcl::PointXYZRGB>);

    for (const auto& p : proj_cloud->points) {
        pcl::PointXYZRGB p3d;
        p3d.r = 0; p3d.g = 255; p3d.b = 0; // 绿色点

        if (view_name == "xoy") {
            p3d.x = p.x; p3d.y = p.y; p3d.z = 0.0; // Z轴压扁
        }
        else if (view_name == "xoz") {
            p3d.x = p.x; p3d.y = 0.0; p3d.z = p.y; // Y轴压扁 
        }
        else if (view_name == "yoz") {
            p3d.x = 0.0; p3d.y = p.x; p3d.z = p.y; // X轴压扁 
        }
        cloud_save->push_back(p3d);
    }

    // 3. 保存
    std::string filename = dir + "proj_" + std::to_string(result_cnt - 1) +
        "_id_" + std::to_string(cluster_id) + "_" + view_name + ".pcd";

    pcl::io::savePCDFileASCII(filename, *cloud_save);
}

// =================================================================================
// 辅助函数: 判断 2D 点集是否呈三角形收敛特征
// =================================================================================
// 输入: cloud (3D点云), dim1, dim2 (投影轴 0=x, 1=y, 2=z), cluster_id 
bool isProjectedTriangle(const pcl::PointCloud<PointType>::Ptr& cloud,
    int dim1, int dim2,
    int cluster_id) {

    if (cloud->points.size() < g_detect_params.min_points_proj) return false;

    // 1. 提取 2D 投影点 
    pcl::PointCloud<pcl::PointXYZ>::Ptr proj_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    for (const auto& p : cloud->points) {
        pcl::PointXYZ p2d;
        p2d.x = (dim1 == 0) ? p.x : ((dim1 == 1) ? p.y : p.z);
        p2d.y = (dim2 == 0) ? p.x : ((dim2 == 1) ? p.y : p.z);
        p2d.z = 0.0; // 强制 Z=0
        proj_cloud->push_back(p2d);
    }

    // 保存投影可视化
    std::string view_name = "unknown";
    if (dim1 == 0 && dim2 == 1) view_name = "xoy";
    else if (dim1 == 0 && dim2 == 2) view_name = "xoz"; // X是横轴, Z是纵轴
    else if (dim1 == 1 && dim2 == 2) view_name = "yoz"; // Y是横轴, Z是纵轴

    //saveProjectionPCD(proj_cloud, cluster_id, view_name);

    // 2. 2D PCA 对齐
    Eigen::Vector4f centroid;
    pcl::compute3DCentroid(*proj_cloud, centroid);
    Eigen::Matrix3f covariance;
    pcl::computeCovarianceMatrixNormalized(*proj_cloud, centroid, covariance);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> eigen_solver(covariance, Eigen::ComputeEigenvectors);

    // 特征值最大的方向 -> 三角形的高
    Eigen::Vector2f major_axis(eigen_solver.eigenvectors()(0, 2), eigen_solver.eigenvectors()(1, 2));
    // 特征值次大的方向 -> 三角形的底
    Eigen::Vector2f minor_axis(eigen_solver.eigenvectors()(0, 1), eigen_solver.eigenvectors()(1, 1));

    // 3. 切片统计
    std::vector<std::pair<double, double>> local_points;
    double min_h = 1e6, max_h = -1e6;

    for (const auto& p : proj_cloud->points) {
        Eigen::Vector2f vec(p.x - centroid[0], p.y - centroid[1]);
        double h = vec.dot(major_axis);
        double w = std::abs(vec.dot(minor_axis));
        local_points.push_back({ h, w });

        if (h < min_h) min_h = h;
        if (h > max_h) max_h = h;
    }

    // 4. 宽度比率判定
    double range_h = max_h - min_h;
    if (range_h < 0.05) return false;

    double sum_w_lower = 0, cnt_lower = 0;
    double sum_w_upper = 0, cnt_upper = 0;

    for (const auto& pp : local_points) {
        double h = pp.first;
        double w = pp.second;

        if (h < min_h + range_h * 0.3) {
            sum_w_lower += w;
            cnt_lower++;
        }
        else if (h > min_h + range_h * 0.7) {
            sum_w_upper += w;
            cnt_upper++;
        }
    }

    if (cnt_lower == 0 || cnt_upper == 0) return false;

    double avg_w_lower = sum_w_lower / cnt_lower;
    double avg_w_upper = sum_w_upper / cnt_upper;

    double ratio = 1.0;
    if (avg_w_lower > avg_w_upper) ratio = avg_w_lower / (avg_w_upper + 0.001);
    else ratio = avg_w_upper / (avg_w_lower + 0.001);

    return (ratio > g_detect_params.taper_ratio);
}

// =================================================================================
// 辅助函数：聚类去噪函数剔除悬空噪点
// =================================================================================
void cleanCluster(const pcl::PointCloud<PointType>::Ptr& cloud_in,
    pcl::PointCloud<PointType>::Ptr& cloud_clean) {

    if (cloud_in->size() < 10) {
        *cloud_clean = *cloud_in;
        return;
    }

    // 使用统计滤波器 (StatisticalOutlierRemoval)
    // 计算每个点到临近点的平均距离，剔除距离过大的点
    pcl::StatisticalOutlierRemoval<PointType> sor;
    sor.setInputCloud(cloud_in);
    sor.setMeanK(g_detect_params.sor_mean_k); // 临近点数量
    sor.setStddevMulThresh(g_detect_params.sor_std_dev); // 标准差倍数阈值

    sor.filter(*cloud_clean);
}

// =================================================================================
// 辅助函数：用于画 OBB 线框
// =================================================================================
void addLineToCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud,
    Eigen::Vector3f p1, Eigen::Vector3f p2,
    int r, int g, int b) {
    double dist = (p1 - p2).norm();
    int num_points = static_cast<int>(dist / 0.02) + 1;
    for (int i = 0; i <= num_points; ++i) {
        float t = (float)i / num_points;
        pcl::PointXYZRGB p;
        Eigen::Vector3f pt = p1 + t * (p2 - p1);
        p.x = pt.x(); p.y = pt.y(); p.z = pt.z();
        p.r = r; p.g = g; p.b = b;
        cloud->push_back(p);
    }
}

// =================================================================================
// 辅助函数：判断倒伏锥的方向
// =================================================================================
// 返回 1 表示主轴正方向是尖端，负方向是底面
// 返回 -1 表示主轴负方向是尖端，正方向是底面
int getLyingConeDirection(const pcl::PointCloud<PointType>::Ptr& cloud,
    const Eigen::Vector3f& center,
    const Eigen::Vector3f& major_axis) {
    double sum_dist_pos = 0; int cnt_pos = 0;
    double sum_dist_neg = 0; int cnt_neg = 0;

    for (const auto& p : cloud->points) {
        Eigen::Vector3f vec(p.x - center.x(), p.y - center.y(), p.z - center.z());
        double proj = vec.dot(major_axis); // 在主轴上的投影长度

        // 计算点到轴线的垂直距离
        double dist_to_axis = (vec - proj * major_axis).norm();

        if (proj > 0) { // 在正半轴的一侧
            sum_dist_pos += dist_to_axis;
            cnt_pos++;
        }
        else { // 在负半轴的一侧
            sum_dist_neg += dist_to_axis;
            cnt_neg++;
        }
    }

    double avg_width_pos = (cnt_pos > 0) ? sum_dist_pos / cnt_pos : 0;
    double avg_width_neg = (cnt_neg > 0) ? sum_dist_neg / cnt_neg : 0;

    // 哪边更窄，哪边就是尖端。
    // 如果正方向宽度 < 负方向宽度，则正方向是尖端 
    return (avg_width_pos < avg_width_neg) ? 1 : -1;
}

// =================================================================================
// 核心识别函数
// =================================================================================
void detectCones(std::vector<Cluster>& clusters) {
    if (clusters.empty()) return;

    int cone_count = 0;

    for (auto& cluster : clusters) {
        if (cluster.cloud->points.size() < 5) {
            cluster.type = "Noise";
            continue;
        }

        const size_t point_count = cluster.cloud->points.size();

        // =====================================================
        // 第一阶段：基于原始点云进行 PCA 和 初步特征提取
        // =====================================================
        pcl::PCA<PointType> pca_raw;
        pca_raw.setInputCloud(cluster.cloud);
        Eigen::Vector3f center_raw = pca_raw.getMean().head<3>();
        Eigen::Matrix3f rot_raw = pca_raw.getEigenVectors();

        // 计算原始包围盒尺寸 (用于判断是否为墙壁，以及倒伏特征)
        pcl::PointCloud<PointType>::Ptr cloud_proj_raw(new pcl::PointCloud<PointType>);
        pca_raw.project(*cluster.cloud, *cloud_proj_raw);
        PointType min_pt, max_pt;
        pcl::getMinMax3D(*cloud_proj_raw, min_pt, max_pt);

        double L_raw = max_pt.x - min_pt.x;
        double W_raw = max_pt.y - min_pt.y;
        double H_raw = max_pt.z - min_pt.z; // PCA下的厚度

        // 对墙壁等大物体初筛
        if (L_raw > g_detect_params.cone_max_len || W_raw > g_detect_params.cone_max_dia) {
            cluster.type = "Wall/Large";
            cluster.is_cone = false;
            cluster.dimensions = Eigen::Vector3f(L_raw, W_raw, H_raw);
            continue; // 直接跳过
        }



        // 计算原始物理高度 (World Z)
        PointType phys_min_pt, phys_max_pt;
        pcl::getMinMax3D(*cluster.cloud, phys_min_pt, phys_max_pt);
        double phys_h_world = phys_max_pt.z - phys_min_pt.z;

        // 获取最低点的高度 (Min Z)
        double min_z_world = phys_min_pt.z;

        double FLYING_THRESH = 0.5;

        if (min_z_world > FLYING_THRESH) {
            cluster.type = "Flying/Ceiling"; // 标记为悬空物体
            cluster.is_cone = false;
            cluster.dimensions = Eigen::Vector3f(L_raw, W_raw, H_raw);
            continue; // 直接跳过，不画框
        }

        // 投影判定 
        bool xy_is_tri = isProjectedTriangle(cluster.cloud, 0, 1, cluster.id);
        bool xz_is_tri = isProjectedTriangle(cluster.cloud, 0, 2, cluster.id);
        bool yz_is_tri = isProjectedTriangle(cluster.cloud, 1, 2, cluster.id);

        cluster.is_cone = false;

        // 预分配底面角点容器
        cluster.viz_base_corners.clear();

        // =====================================================
        // 第二阶段：分支处理
        // =====================================================

        // 使用高度作为第一判断依据
        bool is_tall = phys_h_world > g_detect_params.lying_max_h;

        //计算长宽比
        double aspect_ratio = (L_raw > W_raw) ? (L_raw / (W_raw + 0.001)) : (W_raw / (L_raw + 0.001));

        double dynamic_max_ratio = 3.5;
        if (L_raw > 0.7) {
            dynamic_max_ratio = 2.5;
        }


        // 倒伏交通锥 
        if (!is_tall && (xy_is_tri || (L_raw > 0.3 && L_raw < 1.2 && L_raw / W_raw > 1.5 && H_raw < 0.3))&& H_raw > 0.1
            && point_count <= g_detect_params.cone_max_points) {
            cluster.type = "Lying Cone";
            cluster.is_cone = true;

            cluster.center = center_raw;
            cluster.rot_mat = rot_raw;
            cluster.dimensions = Eigen::Vector3f(L_raw, W_raw, H_raw);
            cluster.length_vec = rot_raw.col(0); // PCA主轴

            // 原始OBB中心
            Eigen::Vector3f c_local;
            c_local[0] = min_pt.x + L_raw / 2.0;
            c_local[1] = min_pt.y + W_raw / 2.0;
            c_local[2] = min_pt.z + H_raw / 2.0;
            cluster.obb_center = rot_raw * c_local + center_raw;

            // 计算倒伏锥的几何方向用于可视化
            Eigen::Vector3f v_len = cluster.rot_mat.col(0); // 长度方向
            Eigen::Vector3f v_wid = cluster.rot_mat.col(1); // 宽度方向
            Eigen::Vector3f v_hgt = cluster.rot_mat.col(2); // 高度/厚度方向

            float half_l = L_raw / 2.0f;
            float half_w = W_raw / 2.0f;
            float half_h = H_raw / 2.0f;

            // 判断尖端方向
            int dir = getLyingConeDirection(cluster.cloud, cluster.obb_center, v_len);

            // dir = 1: 正方向是尖端，负方向是底面
            // dir = -1: 负方向是尖端，正方向是底面

            // 计算顶点- 位于 OBB 的一端中心
            cluster.viz_apex = cluster.obb_center + v_len * (dir * half_l);

            // 计算底面中心 - 位于 OBB 的另一端中心
            Eigen::Vector3f base_center = cluster.obb_center - v_len * (dir * half_l);

            // 计算底面四个角点 
            cluster.viz_base_corners.push_back(base_center - v_wid * half_w - v_hgt * half_h);
            cluster.viz_base_corners.push_back(base_center + v_wid * half_w - v_hgt * half_h);
            cluster.viz_base_corners.push_back(base_center + v_wid * half_w + v_hgt * half_h);
            cluster.viz_base_corners.push_back(base_center - v_wid * half_w + v_hgt * half_h);
        }

        // 直立交通锥
        else if (is_tall && (xz_is_tri || yz_is_tri) && (W_raw < 0.8 && L_raw < 1.0)
            && (aspect_ratio < dynamic_max_ratio)
            && point_count <= g_detect_params.cone_max_points) {
            cluster.type = "Standing Cone";
            cluster.is_cone = true;

            // 1. 去噪 
            pcl::PointCloud<PointType>::Ptr cloud_clean(new pcl::PointCloud<PointType>);
            cleanCluster(cluster.cloud, cloud_clean);

            if (cloud_clean->size() < 5) {
                cluster.is_cone = false;
                cluster.type = "Noise (After Clean)";
                continue;
            }

            // 更新为干净点云
            *cluster.cloud = *cloud_clean;

            // 重新计算中心点 (Mean)
            Eigen::Vector4f centroid_clean;
            pcl::compute3DCentroid(*cloud_clean, centroid_clean);
            Eigen::Vector3f center_pos = centroid_clean.head<3>();

            // 基于中位数的修正
            std::vector<double> abs_diffs_x;
            std::vector<double> abs_diffs_y;
            abs_diffs_x.reserve(cloud_clean->size());
            abs_diffs_y.reserve(cloud_clean->size());

            // 收集所有点到中心的水平距离绝对值
            for (const auto& p : cloud_clean->points) {
                abs_diffs_x.push_back(std::abs(p.x - center_pos.x()));
                abs_diffs_y.push_back(std::abs(p.y - center_pos.y()));
            }

            // 排序以获取中位数
            std::sort(abs_diffs_x.begin(), abs_diffs_x.end());
            std::sort(abs_diffs_y.begin(), abs_diffs_y.end());

            double median_dist_x = 0.0;
            double median_dist_y = 0.0;

            if (!abs_diffs_x.empty()) {
                median_dist_x = abs_diffs_x[abs_diffs_x.size() / 2];
                median_dist_y = abs_diffs_y[abs_diffs_y.size() / 2];
            }

         
            // 取 X 和 Y 中位数的平均值作为半径
            double robust_half_width = (median_dist_x + median_dist_y) / 2.0;

            double diameter = robust_half_width * 3.5;

            // 限制最大直径 
            if (diameter > g_detect_params.cone_max_dia) diameter = g_detect_params.cone_max_dia;
            // 限制最小直径 
            if (diameter < 0.20) diameter = 0.20;

            // 质心位置修正 
            Eigen::Vector2f dir_vec(center_pos.x(), center_pos.y());

            // 只有当距离足够远才计算方向，防止除以0
            if (dir_vec.norm() > 0.1) {
                dir_vec.normalize(); 

                
                double shift_distance = (diameter / 2.0) * 0.4;

                center_pos.x() += dir_vec.x() * shift_distance;
                center_pos.y() += dir_vec.y() * shift_distance;

            }

            // 5. 计算高度 使用 95% 分位数切顶
            std::vector<double> z_vals;
            z_vals.reserve(cloud_clean->size());
            for (const auto& p : cloud_clean->points) z_vals.push_back(p.z);

            std::sort(z_vals.begin(), z_vals.end());
            int idx_95 = static_cast<int>(z_vals.size() * 0.95); // 切掉 5%
            if (idx_95 >= z_vals.size()) idx_95 = z_vals.size() - 1;

            double min_z = z_vals[0];
            double max_z = z_vals[idx_95];
            double height = max_z - min_z;

            double theoretical_height = diameter * 1.5;
            if (height < theoretical_height * 0.8) { 
                height = theoretical_height * 0.9;
            }

            // 6. 构造最终的 OBB 信息
            cluster.rot_mat = Eigen::Matrix3f::Identity();
            cluster.dimensions = Eigen::Vector3f(diameter, diameter, height);

            cluster.obb_center = center_pos;
            cluster.obb_center.z() = min_z + height / 2.0;

            cluster.center = center_pos;
            cluster.length_vec = Eigen::Vector3f(0, 0, 1);

            //  计算直立锥的棱锥几何
            float half_d = diameter / 2.0f;
            float half_h = height / 2.0f;

            cluster.viz_apex = cluster.obb_center + Eigen::Vector3f(0, 0, half_h);
            Eigen::Vector3f base_center = cluster.obb_center - Eigen::Vector3f(0, 0, half_h);

            cluster.viz_base_corners.push_back(base_center + Eigen::Vector3f(-half_d, -half_d, 0));
            cluster.viz_base_corners.push_back(base_center + Eigen::Vector3f(half_d, -half_d, 0));
            cluster.viz_base_corners.push_back(base_center + Eigen::Vector3f(half_d, half_d, 0));
            cluster.viz_base_corners.push_back(base_center + Eigen::Vector3f(-half_d, half_d, 0));
        }else {
            cluster.type = "Unknown";
            cluster.is_cone = false;
            
            cluster.dimensions = Eigen::Vector3f(L_raw, W_raw, H_raw);

            cluster.obb_center = center_raw; 
        }

        if (cluster.is_cone) cone_count++;
    }

    if (cone_count > 0) {
        std::cout << "[Detection] Identified " << cone_count << " traffic cones!" << std::endl;
    }
}

// =================================================================================
// 可视化辅助
// =================================================================================
void saveDetectionVis(const std::string& cloud_path,
    const pcl::PointCloud<PointType>::Ptr& cloud_full,
    const Segmentation& seg_road,
    const Segmentation& seg_neg,
    const Segmentation& seg_pos,
    const std::vector<Cluster>& clusters) {

    pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud_vis(new pcl::PointCloud<pcl::PointXYZRGB>);

    // 1. 画背景
    cloud_vis->resize(cloud_full->size());
    std::vector<bool> painted(cloud_full->size(), false);

    // 默认红色 (障碍物)
    for (size_t i = 0; i < cloud_full->size(); ++i) {
        cloud_vis->points[i].x = cloud_full->points[i].x;
        cloud_vis->points[i].y = cloud_full->points[i].y;
        cloud_vis->points[i].z = cloud_full->points[i].z;
        cloud_vis->points[i].r = 237; cloud_vis->points[i].g = 29; cloud_vis->points[i].b = 33;
    }
    // 涂绿色 (地面)
    for (int idx : seg_road.indices) {
        if (idx < cloud_vis->size()) {
            cloud_vis->points[idx].r = 150; cloud_vis->points[idx].g = 255; cloud_vis->points[idx].b = 10;
            painted[idx] = true;
        }
    }
    // 涂黑色 (噪点/地下)
    for (int idx : seg_neg.indices) {
        if (idx < cloud_vis->size() && !painted[idx]) {
            cloud_vis->points[idx].r = 0; cloud_vis->points[idx].g = 0; cloud_vis->points[idx].b = 0;
            painted[idx] = true;
        }
    }

    // 2. 画 OBB  Pyramid 
    for (const auto& cluster : clusters) {
        if (!cluster.is_cone) continue;

        int br = 255, bg = 255, bb = 255; // 白色线框

        if (cluster.viz_base_corners.size() == 4) {
            // 画底面  
            addLineToCloud(cloud_vis, cluster.viz_base_corners[0], cluster.viz_base_corners[1], br, bg, bb);
            addLineToCloud(cloud_vis, cluster.viz_base_corners[1], cluster.viz_base_corners[2], br, bg, bb);
            addLineToCloud(cloud_vis, cluster.viz_base_corners[2], cluster.viz_base_corners[3], br, bg, bb);
            addLineToCloud(cloud_vis, cluster.viz_base_corners[3], cluster.viz_base_corners[0], br, bg, bb);

            // 画侧棱 
            addLineToCloud(cloud_vis, cluster.viz_base_corners[0], cluster.viz_apex, br, bg, bb);
            addLineToCloud(cloud_vis, cluster.viz_base_corners[1], cluster.viz_apex, br, bg, bb);
            addLineToCloud(cloud_vis, cluster.viz_base_corners[2], cluster.viz_apex, br, bg, bb);
            addLineToCloud(cloud_vis, cluster.viz_base_corners[3], cluster.viz_apex, br, bg, bb);
        }
        else {
            

        }
    }

    if (!cloud_vis->empty()) {
        ensureDirectoryExists("../det_results/");
        std::string save_path = "../det_results/detect_" + std::to_string(result_cnt - 1) + ".pcd";
        pcl::io::savePCDFileASCII(save_path, *cloud_vis);
        std::cout << "[Detection] Saved Full Scene with OBB to " << save_path << std::endl;
    }

    saveDetectionMetadata(cloud_path, clusters);
}

#endif // DETECTION_H
