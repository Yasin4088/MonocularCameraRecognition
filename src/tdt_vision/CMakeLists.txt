cmake_minimum_required(VERSION 3.22)
project(tdt_vision)

set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include_directories(  
    "detect/include"
    "detect_fly/include"
    "resolve/include"
    "calibrate/include"
    "calibrate_fly/include"
    "camera/include"
    "record/include"
)

find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/TDT_Camera" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/camera/include/TDT_CameraApi.h")
    include_directories("TDT_Camera/include")
    add_subdirectory(TDT_Camera) # tdt新相机

    set(CAMERA_NODE "camera")   # 相机节点名称
    file(GLOB_RECURSE CAMERA_SRCS "camera/src/tdt_camera_node.cpp")
    ament_auto_add_library(${CAMERA_NODE} SHARED
        ${CAMERA_SRCS}
    )
    target_link_libraries(${CAMERA_NODE}
        TDT_Camera
    )
    rclcpp_components_register_node(${CAMERA_NODE}
        PLUGIN "tdt_vision::TDTCameraNode"
        EXECUTABLE ${CAMERA_NODE}_node
    )
else()
    message(WARNING "Skip camera node: missing TDT_Camera SDK sources/headers.")
endif()

option(CUDA_USE_STATIC_CUDA_RUNTIME OFF)
set(CMAKE_BUILD_TYPE Debug)
option(ENABLE_TRT_DETECT "Build TensorRT-based detect/detect_fly modules" OFF)

add_subdirectory(utils)
include_directories(${PROJECT_SOURCE_DIR}/utils/include)

find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND AND ENABLE_TRT_DETECT)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "" OR CMAKE_CUDA_ARCHITECTURES STREQUAL "all-major")
        # CMake 3.22 with some NVCC versions does not handle "all-major" reliably.
        set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures" FORCE)
    endif()
    enable_language(CUDA)
    include(${PROJECT_SOURCE_DIR}/cmake/modules/libnvinferConfig.cmake)
    if(nvinfer_LIBRARY AND nvonnxparser_LIBRARY)
        message(STATUS "Using CUDA ${CUDAToolkit_VERSION} and TensorRT ${nvinfer_LIBRARY}")
        add_definitions(-D use_tensorrt)
        include_directories(${nvinfer_INCLUDE_DIRS})

        add_subdirectory(infer)
        include_directories(${PROJECT_SOURCE_DIR}/infer/include)

        set(RADAR_DETECT "radar_detect")
        file(GLOB_RECURSE RADAR_DETECT_SRCS "detect/src/*.cpp")
        ament_auto_add_library(${RADAR_DETECT} SHARED
            ${RADAR_DETECT_SRCS}
        )
        target_link_libraries(${RADAR_DETECT}
            utils
            infer
            ${nvinfer_LIBRARY}
            ${nvonnxparser_LIBRARY}
            CUDA::cudart
            fmt
            ${PCL_LIBRARIES}
        )
        rclcpp_components_register_node(${RADAR_DETECT}
            PLUGIN "tdt_radar::Detect"
            EXECUTABLE ${RADAR_DETECT}_node
        )

        set(RADAR_DETECT_FLY "radar_detect_fly")
        file(GLOB_RECURSE RADAR_DETECT_FLY_SRCS "detect_fly/src/*.cpp")
        ament_auto_add_library(${RADAR_DETECT_FLY} SHARED
            ${RADAR_DETECT_FLY_SRCS}
        )
        target_link_libraries(${RADAR_DETECT_FLY}
            utils
            infer
            ${nvinfer_LIBRARY}
            ${nvonnxparser_LIBRARY}
            CUDA::cudart
            fmt
        )
        rclcpp_components_register_node(${RADAR_DETECT_FLY}
            PLUGIN "tdt_radar::DetectFly"
            EXECUTABLE ${RADAR_DETECT_FLY}_node
        )
    else()
        message(WARNING "Skip detect/detect_fly: TensorRT libraries not found.")
    endif()
else()
    if(NOT ENABLE_TRT_DETECT)
        message(STATUS "Skip detect/detect_fly: ENABLE_TRT_DETECT=OFF.")
    else()
        message(WARNING "Skip detect/detect_fly: CUDA toolkit not found.")
    endif()
endif()

set(RADAR_RESOLVE "radar_resolve")
file(GLOB_RECURSE RADAR_RESOLVE_SRCS "resolve/src/*.cpp")

ament_auto_add_library(${RADAR_RESOLVE} SHARED
    ${RADAR_RESOLVE_SRCS}
)
target_link_libraries(${RADAR_RESOLVE}
    utils
)
rclcpp_components_register_node(${RADAR_RESOLVE}
    PLUGIN "tdt_radar::Resolve"
    EXECUTABLE ${RADAR_RESOLVE}_node
)

set(RADAR_CALIBRATE "radar_calibrate")
file(GLOB_RECURSE RADAR_CALIBRATE_SRCS "calibrate/src/*.cpp")
ament_auto_add_library(${RADAR_CALIBRATE} SHARED
    ${RADAR_CALIBRATE_SRCS}
)
target_link_libraries(${RADAR_CALIBRATE}
    utils
)
rclcpp_components_register_node(${RADAR_CALIBRATE}
    PLUGIN "tdt_radar::Calibrate"
    EXECUTABLE ${RADAR_CALIBRATE}_node
)

set(RADAR_CALIBRATE_FLY "radar_calibrate_fly")
file(GLOB_RECURSE RADAR_CALIBRATE_FLY_SRCS "calibrate_fly/src/*.cpp")
ament_auto_add_library(${RADAR_CALIBRATE_FLY} SHARED
    ${RADAR_CALIBRATE_FLY_SRCS}
)
target_link_libraries(${RADAR_CALIBRATE_FLY}
    utils
)
rclcpp_components_register_node(${RADAR_CALIBRATE_FLY}
    PLUGIN "tdt_radar::CalibrateFly"
    EXECUTABLE ${RADAR_CALIBRATE_FLY}_node
)

set(RADAR_RECORD_NODE "radar_record") # radar_record节点名称
file(GLOB_RECURSE RADAR_RECORD_SRCS "record/src/*.cpp")
ament_auto_add_library(${RADAR_RECORD_NODE} SHARED
    ${RADAR_RECORD_SRCS}
)
target_link_libraries(${RADAR_RECORD_NODE}
    utils
)
rclcpp_components_register_node(${RADAR_RECORD_NODE}
    PLUGIN "tdt_radar::Record"
    EXECUTABLE ${RADAR_RECORD_NODE}_node
)

install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../../config/RM2026.png DESTINATION share/${PROJECT_NAME}/maps)

ament_auto_package(
    INSTALL_TO_SHARE
    launch
    maps
)
