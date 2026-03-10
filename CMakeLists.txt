cmake_minimum_required(VERSION 3.0)
project(Cccc)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_BUILD_TYPE Release)

# 1. 寻找依赖库 (去掉 catkin, 只留核心库)
find_package(PCL 1.7 REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Boost REQUIRED COMPONENTS filesystem system)
# NLopt 通常直接链接库文件即可

# 2. 包含头文件路径
include_directories(
    include
    ${PCL_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
    ${Boost_INCLUDE_DIRS}
    /usr/include  # nlopt 通常在这里
)

# 3. 链接库路径
link_directories(
    ${PCL_LIBRARY_DIRS}
)
add_definitions(${PCL_DEFINITIONS})

# 4. 自动查找 src 下的所有 .cpp 文件
file(GLOB SOURCES "src/*.cpp")

# 5. 生成可执行文件
add_executable(Cccc ${SOURCES})

# 6. 链接所有依赖库
target_link_libraries(Cccc
    ${PCL_LIBRARIES}
    ${Boost_LIBRARIES}
    nlopt        # 链接 nlopt 优化库
    pthread
)