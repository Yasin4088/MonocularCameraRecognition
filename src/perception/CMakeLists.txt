cmake_minimum_required(VERSION 3.8)
project(monocular_map)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS scripts/monocular_map_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME} FILES_MATCHING PATTERN "*.launch.py")

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  # ament probes pytest at configure time as well as running it at test time.
  set(_pytest_autoload "$ENV{PYTEST_DISABLE_PLUGIN_AUTOLOAD}")
  set(ENV{PYTEST_DISABLE_PLUGIN_AUTOLOAD} 1)
  ament_add_pytest_test(pipeline_test test/test_pipeline.py
    ENV "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
    APPEND_ENV "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}")
  ament_add_pytest_test(camera_config_test test/test_camera_config.py
    ENV "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1")
  set(ENV{PYTEST_DISABLE_PLUGIN_AUTOLOAD} "${_pytest_autoload}")
endif()

ament_package()
