#include "camera_intrinsics.hpp"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

namespace
{

class CameraIntrinsicsTest : public testing::Test
{
protected:
  void write_calibration(const cv::Mat & distortion)
  {
    cv::FileStorage storage(path_, cv::FileStorage::WRITE);
    storage << "image_width" << 1280 << "image_height" << 960;
    storage << "camera_matrix" <<
      (cv::Mat_<double>(3, 3) << 800.0, 0.0, 640.0, 0.0, 810.0, 480.0, 0.0, 0.0, 1.0);
    if (!distortion.empty()) {
      storage << "dist_coeffs" << distortion;
    }
  }

  void TearDown() override {std::remove(path_.c_str());}

  const std::string path_ = cv::tempfile(".yaml");
};

TEST_F(CameraIntrinsicsTest, PublishesOpenCvIntrinsicsInRosMessage)
{
  write_calibration((cv::Mat_<double>(1, 5) << -0.1, 0.2, 0.03, -0.04, 0.5));

  const auto info = hik_camera_ros2_driver::read_camera_intrinsics(path_);
  EXPECT_EQ(info.width, 1280u);
  EXPECT_EQ(info.height, 960u);
  EXPECT_EQ(info.distortion_model, "plumb_bob");
  EXPECT_EQ(info.d, (std::vector<double>{-0.1, 0.2, 0.03, -0.04, 0.5}));
  EXPECT_EQ(info.k, (std::array<double, 9>{800, 0, 640, 0, 810, 480, 0, 0, 1}));
  EXPECT_EQ(info.r, (std::array<double, 9>{1, 0, 0, 0, 1, 0, 0, 0, 1}));
  EXPECT_EQ(info.p, (std::array<double, 12>{800, 0, 640, 0, 0, 810, 480, 0, 0, 0, 1, 0}));
}

TEST_F(CameraIntrinsicsTest, AcceptsColumnVectorsAndSelectsRosDistortionModel)
{
  write_calibration((cv::Mat_<double>(4, 1) << 0.1, 0.2, 0.3, 0.4));
  auto info = hik_camera_ros2_driver::read_camera_intrinsics(path_);
  EXPECT_EQ(info.distortion_model, "plumb_bob");
  EXPECT_EQ(info.d, (std::vector<double>{0.1, 0.2, 0.3, 0.4, 0.0}));

  write_calibration((cv::Mat_<double>(8, 1) << 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8));
  info = hik_camera_ros2_driver::read_camera_intrinsics(path_);
  EXPECT_EQ(info.distortion_model, "rational_polynomial");
  EXPECT_EQ(info.d, (std::vector<double>{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8}));
}

TEST_F(CameraIntrinsicsTest, RejectsAbsentOrMalformedDistortion)
{
  write_calibration(cv::Mat());
  EXPECT_THROW(hik_camera_ros2_driver::read_camera_intrinsics(path_), std::runtime_error);
  write_calibration(cv::Mat::zeros(2, 2, CV_64F));
  EXPECT_THROW(hik_camera_ros2_driver::read_camera_intrinsics(path_), std::runtime_error);
}

}  // namespace
