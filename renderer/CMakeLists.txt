cmake_minimum_required(VERSION 3.16)
project(gs_window_renderer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Window / context: SDL2 (the only file that includes SDL is src/platform_sdl.cpp).
find_package(SDL2 REQUIRED)
# OpenGL ES 3.0 (headers GLES3/gl3.h, library libGLESv2).
find_library(GLESV2_LIBRARY NAMES GLESv2 REQUIRED)
find_path(GLES3_INCLUDE_DIR NAMES GLES3/gl3.h REQUIRED)

add_executable(gs_window_renderer
  src/main.cpp
  src/scene.cpp
  src/profile.cpp
  src/platform.cpp
  src/platform_sdl.cpp
  src/gl_util.cpp
  src/png_writer.cpp
  src/splat_renderer.cpp
  src/eye_input.cpp
  src/object_drag.cpp
  src/game.cpp
  src/cat_visibility.cpp
  src/frame_stream.cpp
  src/stats.cpp
  src/hud.cpp
)
target_include_directories(gs_window_renderer PRIVATE ${SDL2_INCLUDE_DIRS} ${GLES3_INCLUDE_DIR})
target_link_libraries(gs_window_renderer PRIVATE ${SDL2_LIBRARIES} ${GLESV2_LIBRARY})
# Network picture (src/frame_stream.cpp): worker thread; libturbojpeg is loaded with dlopen at run time.
find_package(Threads REQUIRED)
target_link_libraries(gs_window_renderer PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
# Optional board platform (raw EGL on a GBM device, headless or KMS scan-out): GSW_PLATFORM=egl at run time.
find_library(EGL_LIBRARY NAMES EGL)
find_library(GBM_LIBRARY NAMES gbm)
find_library(DRM_LIBRARY NAMES drm)
find_path(GBM_INCLUDE_DIR NAMES gbm.h)
find_path(DRM_INCLUDE_DIR NAMES drm.h PATH_SUFFIXES libdrm drm)
find_path(XF86DRM_INCLUDE_DIR NAMES xf86drmMode.h)
if(EGL_LIBRARY AND GBM_LIBRARY AND DRM_LIBRARY AND GBM_INCLUDE_DIR AND DRM_INCLUDE_DIR AND XF86DRM_INCLUDE_DIR)
  target_sources(gs_window_renderer PRIVATE src/platform_egl.cpp)
  target_compile_definitions(gs_window_renderer PRIVATE GSW_HAVE_EGL_GBM)
  target_include_directories(gs_window_renderer PRIVATE ${GBM_INCLUDE_DIR} ${DRM_INCLUDE_DIR} ${XF86DRM_INCLUDE_DIR})
  target_link_libraries(gs_window_renderer PRIVATE ${EGL_LIBRARY} ${GBM_LIBRARY} ${DRM_LIBRARY})
else()
  message(STATUS "EGL/GBM/DRM development files not found: building without the GSW_PLATFORM=egl platform")
endif()
# Default locations of the shaders and the device profile (both can be overridden at run time).
target_compile_definitions(gs_window_renderer PRIVATE GSW_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(gs_window_renderer PRIVATE -Wall -Wextra)
