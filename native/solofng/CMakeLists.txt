cmake_minimum_required(VERSION 3.20)
project(arena-solofng CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(DDNET_INSTA "$ENV{DDNET_INSTA}" CACHE PATH "ddnet-insta server library, built with patches/ddnet-insta.patch")
find_library(DDNET_INSTA_LIBRARY ddnet-insta-server PATHS ${DDNET_INSTA}/lib REQUIRED)
find_package(Threads REQUIRED)

add_library(arena-solofng SHARED ../common/map.cpp game.cpp live.cpp map_file.cpp match.cpp)
target_include_directories(arena-solofng SYSTEM PRIVATE ${DDNET_INSTA}/include)
target_link_libraries(arena-solofng PRIVATE ${DDNET_INSTA_LIBRARY} Threads::Threads)
target_compile_options(arena-solofng PRIVATE -Wall)
install(TARGETS arena-solofng LIBRARY DESTINATION lib)
