#ifndef SEGMENTATION_H
#define SEGMENTATION_H

#include "utils.h"
#include <pcl/common/pca.h>
#include <pcl/common/common.h>
#include <pcl/filters/crop_box.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <queue>
#include <cmath>
#include <numeric>
#include <nlopt.hpp>

// =================================================================================
// 参数
// =================================================================================
struct SegParams {
    // --- 概率函数参数 ---
    double h_max = 1.0;          // 高度概率计算的最大截断值
    double sigma_h = 0.05;       // 高度高斯分布的标准差 (越小对高度越敏感)

    double I_threshold = 120.0;  // 强度阈值 (大于此值认为是高反射物体)
    double k_intensity = 0.1;    // 强度Sigmoid函数的斜率

    double C_sat = 0.05;         // 曲率饱和值

    // --- 自适应平滑权重 (计算 Beta 用) ---
    double ws_h = 15.0;          // 高度差异的权重
    double ws_i = 0.02;          // 强度差异的权重
    double ws_c = 20.0;          // 曲率差异的权重

    // --- 能量函数权重 (Min-Cut 数据项) ---
    double wd_h = 0.8;           // 高度项权重 (主导)
    double wd_i = 0.1;           // 强度项权重
    double wd_c = 0.1;           // 曲率项权重

    // --- 图割平滑项 ---
    double w_smooth_base = 0.5;  // 平滑项的基础权重系数
};

// 全局参数实例 
static SegParams g_seg_params;

//===================================================
// 第一部分：地面高度初始化与优化
//===================================================

// 1. 获取地面高度初始值
pcl::PointCloud<PointType>::Ptr getGroundHeight(const pcl::PointCloud<PointType>::Ptr& cloud, std::vector<std::vector<pcl::PointIndices::Ptr>>& lattice_indices_stack) {
    pcl::PointCloud<PointType>::Ptr height_map(new pcl::PointCloud<PointType>);
    height_map->resize(M * N);

    // 地板锁：防止地下噪点把模型拉到很低
    double GROUND_FLOOR = ZMIN + 0.1;
    // 天花板锁：防止墙顶被当成地面
    double GROUND_CEILING = 0.5;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double mid_x = XMIN + i * DOWNSIZE + DOWNSIZE / 2.0;
            double mid_y = YMIN + j * DOWNSIZE + DOWNSIZE / 2.0;

            height_map->points[i * N + j].x = mid_x;
            height_map->points[i * N + j].y = mid_y;
            // 默认初始化为 NaN (表示该网格无效)
            height_map->points[i * N + j].z = std::numeric_limits<float>::quiet_NaN();

            // --- 裁剪网格 ---
            pcl::CropBox<PointType> crop_box;
            Eigen::Vector4f min_point(mid_x - DOWNSIZE / 2.0, mid_y - DOWNSIZE / 2.0, ZMIN, 1.0);
            Eigen::Vector4f max_point(mid_x + DOWNSIZE / 2.0, mid_y + DOWNSIZE / 2.0, ZMAX, 1.0);
            crop_box.setMin(min_point);
            crop_box.setMax(max_point);
            crop_box.setInputCloud(cloud);

            std::vector<int> indices;
            crop_box.filter(indices);

            pcl::PointIndices::Ptr lattice_indices(new pcl::PointIndices());
            lattice_indices->indices = indices;
            lattice_indices_stack[i][j] = lattice_indices;

            if (indices.empty()) continue;

            // 忽略掉最底部的噪点，取稍微靠上一点的坚实地面

            std::vector<double> z_values;
            z_values.reserve(indices.size());
            for (int idx : indices) {
                z_values.push_back(cloud->points[idx].z);
            }

            // 从小到大排序
            std::sort(z_values.begin(), z_values.end());

            double robust_z = 0.0;

            // 如果点数足够，取第10%小的点(过滤到底部10%的噪点)
            if (z_values.size() > 5) {
                int p10_idx = static_cast<int>(z_values.size() * 0.10);
                robust_z = z_values[p10_idx];
            }
            // 如果点太少，取中位数或最小值 (避免取到唯一的那个噪点)
            else {
                robust_z = z_values[z_values.size() / 2]; // 点很少时，通常不容易有离谱噪点，直接取最小
            }

            // 只有当高度在合理范围内，才认为它是有效的地面种子
            if (robust_z > GROUND_FLOOR && robust_z < GROUND_CEILING) {
                height_map->points[i * N + j].z = robust_z;
            }
            // 否则保持 NaN (让后续优化步骤去填补)
        }
    }

    height_map->width = N;
    height_map->height = M;
    height_map->is_dense = false;
    return height_map;
}


// 2. MRF 优化目标函数 
// 计算当前高度与观测高度的差异代价
double objective(const std::vector<double>& z_new, std::vector<double>& grad, void* data) {
    OptimizationData* optData = static_cast<OptimizationData*>(data);
    std::vector<double> z = optData->z;

    double obj = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        if (!std::isnan(z[i])) {
            double res = std::abs(z_new[i] - z[i]);
            // 使用指数损失函数
            obj -= std::exp(-res);
            if (!grad.empty()) {
                grad[i] = -std::exp(-res) * (z[i] < z_new[i] ? -1 : 1);
            }
        }
        else {
            if (!grad.empty()) grad[i] = 0;
        }
    }
    return obj; //这里返回负值实际上是求最大似然
}

// 3. MRF 优化约束函数 (平滑性约束)
// 保证相邻网格的高度变化不超过 CUR_MAX
void constraint(unsigned m, double* result, unsigned n, const double* z_new, double* grad, void* c_data) {
    // 简单的 4-邻域梯度约束
    int idx = 0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            int current = i * N + j;

            // 约束：右边邻居
            if (i + 1 < M) {
                int right = (i + 1) * N + j;
                result[idx] = std::abs(z_new[current] - z_new[right]) - CUR_MAX;
                if (grad) {
                    for (unsigned k = 0; k < n; ++k) grad[k * m + idx] = 0;
                    grad[current * m + idx] = (z_new[current] > z_new[right]) ? 1.0 : -1.0;
                    grad[right * m + idx] = (z_new[current] > z_new[right]) ? -1.0 : 1.0;
                }
                idx++;
            }
            // 约束：下边邻居
            if (j + 1 < N) {
                int down = i * N + (j + 1);
                result[idx] = std::abs(z_new[current] - z_new[down]) - CUR_MAX;
                if (grad) {
                    for (unsigned k = 0; k < n; ++k) grad[k * m + idx] = 0;
                    grad[current * m + idx] = (z_new[current] > z_new[down]) ? 1.0 : -1.0;
                    grad[down * m + idx] = (z_new[current] > z_new[down]) ? -1.0 : 1.0;
                }
                idx++;
            }
        }
    }
}

// 4. 地面高度优化主函数
void refineGroundHeight(pcl::PointCloud<PointType>::Ptr& cloud, std::vector<double>& initial_guess) {
    // 1. 空洞填补
        // 先算一个全局平均值作为保底
    double sum = 0, cnt = 0;
    for (const auto& p : cloud->points) {
        if (!std::isnan(p.z)) { sum += p.z; cnt++; }
    }
    double default_z = (cnt > 0) ? (sum / cnt) : -0.25;

    // 创建一个临时 grid 方便处理
    std::vector<double> grid_map(M * N);
    for (int i = 0; i < M * N; ++i) {
        if (std::isnan(cloud->points[i].z)) {
            grid_map[i] = default_z;
        }
        else {
            grid_map[i] = cloud->points[i].z;
        }
    }

    // 2. 快速迭代平滑 
    int SMOOTH_ITERATIONS = 5;

    std::vector<double> temp_map = grid_map;
    int dx[] = { 0, 0, 1, -1, 1, 1, -1, -1 };
    int dy[] = { 1, -1, 0, 0, 1, -1, 1, -1 };

    for (int iter = 0; iter < SMOOTH_ITERATIONS; ++iter) {
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                int curr = i * N + j;

                double local_sum = grid_map[curr]; 
                int local_count = 1;

                // 遍历 8 邻域
                for (int k = 0; k < 8; ++k) {
                    int ni = i + dx[k];
                    int nj = j + dy[k];

                    if (ni >= 0 && ni < M && nj >= 0 && nj < N) {
                        local_sum += grid_map[ni * N + nj];
                        local_count++;
                    }
                }

                // 平均化 
                temp_map[curr] = local_sum / local_count;
            }
        }
        // 更新 grid_map
        grid_map = temp_map;
    }

    // 3. 写回结果
    for (int i = 0; i < M * N; ++i) {
        cloud->points[i].z = grid_map[i];

        // 同时更新 initial_guess 供后续使用
        if (initial_guess.size() <= i) initial_guess.push_back(grid_map[i]);
        else initial_guess[i] = grid_map[i];
    }

    std::cout << "Fast Ground Smoothing Applied (" << SMOOTH_ITERATIONS << " iters)." << std::endl;
}

//=================================================
// 第二部分:Min-Cut 分割模块 
//=================================================

// 1. Dinic 算法类
class DinicMaxFlow {
    struct Edge {
        int to;
        double capacity; // 容量
        double flow;     // 当前流量
        int rev;         // 反向边索引
    };

    std::vector<std::vector<Edge>> adj;
    std::vector<int> level;
    std::vector<int> ptr;
    int N_nodes, source, sink;

public:
    DinicMaxFlow(int n, int s, int t) : N_nodes(n), source(s), sink(t) {
        adj.resize(n);
        level.resize(n);
        ptr.resize(n);
    }

    void add_edge(int from, int to, double cap) {
        Edge a = { to, cap, 0, (int)adj[to].size() };
        Edge b = { from, 0, 0, (int)adj[from].size() };
        adj[from].push_back(a);
        adj[to].push_back(b);
    }

    bool bfs() {
        std::fill(level.begin(), level.end(), -1);
        level[source] = 0;
        std::queue<int> q;
        q.push(source);
        while (!q.empty()) {
            int v = q.front();
            q.pop();
            for (auto& edge : adj[v]) {
                if (edge.capacity - edge.flow > 1e-9 && level[edge.to] == -1) {
                    level[edge.to] = level[v] + 1;
                    q.push(edge.to);
                }
            }
        }
        return level[sink] != -1;
    }

    double dfs(int v, double pushed) {
        if (pushed < 1e-9 || v == sink) return pushed;
        for (int& cid = ptr[v]; cid < adj[v].size(); ++cid) {
            auto& edge = adj[v][cid];
            if (level[v] + 1 != level[edge.to] || edge.capacity - edge.flow < 1e-9) continue;
            double tr = dfs(edge.to, std::min(pushed, edge.capacity - edge.flow));
            if (tr < 1e-9) continue;
            edge.flow += tr;
            adj[edge.to][edge.rev].flow -= tr;
            return tr;
        }
        return 0;
    }

    double max_flow() {
        double flow = 0;
        while (bfs()) {
            std::fill(ptr.begin(), ptr.end(), 0);
            while (double pushed = dfs(source, 1e18)) {
                flow += pushed;
            }
        }
        return flow;
    }

    bool is_in_source_partition(int node_idx) {
        return level[node_idx] != -1;
    }
};

// 2. 网格特征结构体
struct GridFeature {
    double max_intensity = 0;
    double curvature = 0;
    double delta_h = 0;
    bool valid = false;
};

// 3. 能量函数概率计算
double prob_height(double delta_h) {
    double val = std::min(std::abs(delta_h), g_seg_params.h_max);
    return 1.0 - std::exp(-(val * val) / (2 * g_seg_params.sigma_h * g_seg_params.sigma_h));
}

double prob_intensity(double intensity) {
    return 1.0 / (1.0 + std::exp(-g_seg_params.k_intensity * (intensity - g_seg_params.I_threshold)));
}

double prob_curvature(double curvature) {
    return std::min(curvature / g_seg_params.C_sat, 1.0);
}

// 4. 核心分割函数 
void getSegmentation(const pcl::PointCloud<PointType>::Ptr& cloud,
    const std::vector<std::vector<pcl::PointIndices::Ptr>>& lattice_indices_stack,
    pcl::PointCloud<PointType>::Ptr& cloud_model,
    Segmentation& seg_pos, Segmentation& seg_neg, Segmentation& seg_road) {

    seg_pos.seg = 1; seg_neg.seg = -1; seg_road.seg = 0;

    // 1：提取特征 (高度、强度、曲率)
    std::vector<GridFeature> grid_features(M * N);

    pcl::PointCloud<PointType>::Ptr cell_cloud(new pcl::PointCloud<PointType>);
    pcl::PCA<PointType> pca;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int node_idx = i * N + j;
            pcl::PointIndices::Ptr indices = lattice_indices_stack[i][j];

            if (indices->indices.empty()) {
                grid_features[node_idx].valid = false;
                continue;
            }

            double max_int = 0;
            double max_z = -1000;

            // 复用 cell_cloud，只做 clear 操作
            cell_cloud->clear();

            for (int idx : indices->indices) {
                const auto& p = cloud->points[idx];
                cell_cloud->push_back(p);
                if (p.intensity > max_int) max_int = p.intensity;
                if (p.z > max_z) max_z = p.z;
            }

            double ground_z = cloud_model->points[node_idx].z;
            if (std::isnan(ground_z)) ground_z = max_z;
            grid_features[node_idx].delta_h = max_z - ground_z;
            grid_features[node_idx].max_intensity = max_int;

            if (cell_cloud->size() >= 3) {
                pca.setInputCloud(cell_cloud);
                Eigen::Vector3f values = pca.getEigenValues();
                double sum = values.sum();
                grid_features[node_idx].curvature = (sum > 1e-6) ? values[2] / sum : 0;
            }
            else {
                grid_features[node_idx].curvature = 0;
            }
            grid_features[node_idx].valid = true;
        }
    }

    // 2：自适应平滑参数
    double sum_sq_diff = 0.0;
    int edge_count = 0;
    // 使用结构体中的平滑权重
    int dx[] = { 1, 0 };
    int dy[] = { 0, 1 };

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int u = i * N + j;
            if (!grid_features[u].valid) continue;
            for (int k = 0; k < 2; k++) {
                int ni = i + dx[k]; int nj = j + dy[k];
                if (ni < M && nj < N) {
                    int v = ni * N + nj;
                    if (grid_features[v].valid) {
                        double diff_h = (grid_features[u].delta_h - grid_features[v].delta_h) * g_seg_params.ws_h;
                        double diff_i = (grid_features[u].max_intensity - grid_features[v].max_intensity) * g_seg_params.ws_i;
                        double diff_c = (grid_features[u].curvature - grid_features[v].curvature) * g_seg_params.ws_c;
                        sum_sq_diff += diff_h * diff_h + diff_i * diff_i + diff_c * diff_c;
                        edge_count++;
                    }
                }
            }
        }
    }
    double beta = (edge_count > 0 && sum_sq_diff > 1e-9) ? 1.0 / (2.0 * sum_sq_diff / edge_count) : 1.0;
    std::cout << "Adaptive Smoothness Beta: " << beta << std::endl;

    //  3：构建图并运行Min-Cut
    int num_nodes = M * N;
    int source = num_nodes; int sink = num_nodes + 1;
    DinicMaxFlow mrf(num_nodes + 2, source, sink);

    // 使用结构体中的权重
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int u = i * N + j;
            if (!grid_features[u].valid) continue;

            double P_h = prob_height(grid_features[u].delta_h);
            double P_i = prob_intensity(grid_features[u].max_intensity);
            double P_c = prob_curvature(grid_features[u].curvature);
            double P_obj = g_seg_params.wd_h * P_h + g_seg_params.wd_i * P_i + g_seg_params.wd_c * P_c;
            P_obj = std::max(1e-4, std::min(P_obj, 1.0 - 1e-4));

            mrf.add_edge(source, u, -std::log(1.0 - P_obj)); // Source -> Node
            mrf.add_edge(u, sink, -std::log(P_obj));         // Node -> Sink

            for (int k = 0; k < 2; k++) {
                int ni = i + dx[k]; int nj = j + dy[k];
                if (ni < M && nj < N) {
                    int v = ni * N + nj;
                    if (grid_features[v].valid) {
                        double diff_h = (grid_features[u].delta_h - grid_features[v].delta_h) * g_seg_params.ws_h;
                        double diff_i = (grid_features[u].max_intensity - grid_features[v].max_intensity) * g_seg_params.ws_i;
                        double diff_c = (grid_features[u].curvature - grid_features[v].curvature) * g_seg_params.ws_c;
                        double smooth_cost = g_seg_params.w_smooth_base * std::exp(-beta * (diff_h * diff_h + diff_i * diff_i + diff_c * diff_c));
                        mrf.add_edge(u, v, smooth_cost);
                        mrf.add_edge(v, u, smooth_cost);
                    }
                }
            }
        }
    }

    std::cout << "Running Graph Cut..." << std::endl;
    mrf.max_flow();

    // 4：输出结果
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int u = i * N + j;
            pcl::PointIndices::Ptr indices = lattice_indices_stack[i][j];

            // 如果网格是空的，跳过
            if (indices->indices.empty()) continue;

            // 1. 获取 Graph Cut 的原始判定结果
            bool is_object = mrf.is_in_source_partition(u);

            // 2. 计算网格内的统计量 (Min, Max, Range)
            double local_min = 100.0;
            double local_max = -100.0;
            for (const int& idx : indices->indices) {
                double z = cloud->points[idx].z;
                if (z < local_min) local_min = z;
                if (z > local_max) local_max = z;
            }
            double z_range = local_max - local_min;
            int point_count = indices->indices.size();

            // 获取当前网格的地面高度模型 (如果是 NaN，用局部最低点兜底)
            double ground_z = cloud_model->points[u].z;
            if (std::isnan(ground_z)) ground_z = local_min;

            // 如果最高点比地面高出 50cm，那不管多稀疏，它肯定不是地面。
            bool is_high = (local_max > ground_z + 0.5);

            // 如果一个网格内点很少且高度差很小，那它大概率是地面扫描线
            bool is_sparse = (point_count < 20); 
            bool is_flat = (z_range < 0.05);     

            if (is_high) {
                is_object = true; // 强制保留高障碍物 
            }
            else if (is_object && is_sparse && is_flat) {
                is_object = false; 
            }

            for (const int& index : indices->indices) {
                const auto& point = cloud->points[index];

                // 既然Grid为障碍物，收紧地面的定义。
                double h_diff = point.z - ground_z;
                if (is_object) {

                    // 1. 地下噪点蓝色
                    if ((h_diff < -0.12) && (z_range > 0.15) && point_count > 9 ) {
                        seg_neg.x.push_back(point.x); seg_neg.y.push_back(point.y); seg_neg.z.push_back(point.z);
                        seg_neg.dist.push_back(h_diff); seg_neg.indices.push_back(index);
                    }
                    // 2. 贴地层绿色
                    else if (h_diff <= 0.04) {
                        seg_road.x.push_back(point.x); seg_road.y.push_back(point.y); seg_road.z.push_back(point.z);
                        seg_road.dist.push_back(0); seg_road.indices.push_back(index);
                    }
                    // 3. 确信物体层红色
                    else {
                        seg_pos.x.push_back(point.x); seg_pos.y.push_back(point.y); seg_pos.z.push_back(point.z);
                        seg_pos.dist.push_back(grid_features[u].delta_h); seg_pos.indices.push_back(index);
                    }
                }
                else {
                    // 非障碍物的处理逻辑
                    if (h_diff < -DISTANCE_NEG) {
                        seg_neg.x.push_back(point.x); seg_neg.y.push_back(point.y); seg_neg.z.push_back(point.z);
                        seg_neg.dist.push_back(h_diff); seg_neg.indices.push_back(index);
                    }
                    //如果点离地面太高，绝对不是地面则强制标红
                    else if (h_diff > 0.1) {
                        seg_pos.x.push_back(point.x); seg_pos.y.push_back(point.y); seg_pos.z.push_back(point.z);
                        seg_pos.dist.push_back(h_diff); seg_pos.indices.push_back(index);
                    }
                    else {
                        seg_road.x.push_back(point.x); seg_road.y.push_back(point.y); seg_road.z.push_back(point.z);
                        seg_road.dist.push_back(h_diff); seg_road.indices.push_back(index);
                    }
                }
            }
        }
    }
}

#endif //SEGMENTATION_H