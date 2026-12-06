#ifndef HIK_CAMERA_ROS2_DRIVER__CAMERA_INTRINSICS_HPP_
#define HIK_CAMERA_ROS2_DRIVER__CAMERA_INTRINSICS_HPP_

#include <string>

#include "sensor_msgs/msg/camera_info.hpp"

namespace hik_camera_ros2_driver
{

sensor_msgs::msg::CameraInfo read_camera_intrinsics(const std::string & path);

}  // namespace hik_camera_ros2_driver

#endif  // HIK_CAMERA_ROS2_DRIVER__CAMERA_INTRINSICS_HPP_
