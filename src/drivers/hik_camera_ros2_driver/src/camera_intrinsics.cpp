#include "camera_intrinsics.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

#include <opencv2/core.hpp>
#include "sensor_msgs/distortion_models.hpp"

namespace hik_camera_ros2_driver
{
namespace
{

uint32_t read_dimension(const cv::FileNode & node, const char * name)
{
  const double value = node.real();
  if (!std::isfinite(value) || value <= 0 ||
    value > std::numeric_limits<uint32_t>::max() || std::floor(value) != value)
  {
    throw std::runtime_error(std::string("Invalid ") + name);
  }
  return static_cast<uint32_t>(value);
}

}  // namespace

sensor_msgs::msg::CameraInfo read_camera_intrinsics(const std::string & path)
{
  cv::FileStorage storage(path, cv::FileStorage::READ);
  if (!storage.isOpened()) {
    throw std::runtime_error("Could not open intrinsics file");
  }

  sensor_msgs::msg::CameraInfo info;
  info.width = read_dimension(storage["image_width"], "image_width");
  info.height = read_dimension(storage["image_height"], "image_height");

  const cv::Mat k = storage["camera_matrix"].mat();
  if (k.rows != 3 || k.cols != 3 || k.channels() != 1 || !cv::checkRange(k)) {
    throw std::runtime_error("Expected a finite 3x3 camera_matrix");
  }
  cv::Mat k64;
  k.convertTo(k64, CV_64F);
  if (k64.at<double>(0, 0) <= 0 || k64.at<double>(1, 1) <= 0) {
    throw std::runtime_error("Expected positive focal lengths in camera_matrix");
  }

  const cv::Mat d = storage["dist_coeffs"].mat();
  const auto count = d.total();
  if ((d.rows != 1 && d.cols != 1) || d.channels() != 1 || !cv::checkRange(d) ||
    (count != 4 && count != 5 && count != 8 && count != 12 && count != 14))
  {
    throw std::runtime_error("Expected a finite OpenCV dist_coeffs vector");
  }
  cv::Mat d64;
  d.reshape(1, 1).convertTo(d64, CV_64F);
  info.d.assign(d64.ptr<double>(), d64.ptr<double>() + count);
  info.distortion_model = count <= 5 ?
    sensor_msgs::distortion_models::PLUMB_BOB : sensor_msgs::distortion_models::RATIONAL_POLYNOMIAL;
  if (count == 4) {
    info.d.push_back(0.0);  // ROS plumb_bob includes k3; OpenCV treats it as zero when omitted.
  }

  // The driver publishes raw images from one camera, with no stereo baseline or rectification.
  for (int row = 0; row < 3; ++row) {
    info.r[row * 3 + row] = 1.0;
    for (int col = 0; col < 3; ++col) {
      info.k[row * 3 + col] = k64.at<double>(row, col);
      info.p[row * 4 + col] = info.k[row * 3 + col];
    }
  }
  return info;
}

}  // namespace hik_camera_ros2_driver
