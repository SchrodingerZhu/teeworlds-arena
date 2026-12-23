cmake_minimum_required(VERSION 3.20)
project(arena-ctf C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(TEEWORLDS_SRC "$ENV{TEEWORLDS_SRC}" CACHE PATH "Teeworlds 0.7.5 source with patches/teeworlds.patch applied")
if(NOT EXISTS "${TEEWORLDS_SRC}/src/engine/server.h")
  message(FATAL_ERROR "Set TEEWORLDS_SRC to the patched Teeworlds source")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)

set(GENERATED ${CMAKE_BINARY_DIR}/generated/generated)
file(MAKE_DIRECTORY ${GENERATED})
function(generate output kind)
  add_custom_command(
    OUTPUT ${GENERATED}/${output}
    COMMAND ${Python3_EXECUTABLE} -B datasrc/compile.py ${kind} > ${GENERATED}/${output}
    WORKING_DIRECTORY ${TEEWORLDS_SRC})
endfunction()
generate(protocol.h network_header)
generate(protocol.cpp network_source)
generate(server_data.h server_content_header)
generate(server_data.cpp server_content_source)
add_custom_command(
  OUTPUT ${GENERATED}/nethash.cpp
  COMMAND ${Python3_EXECUTABLE} -B scripts/cmd5.py src/engine/shared/protocol.h src/game/tuning.h
          src/game/gamecore.cpp ${GENERATED}/protocol.h > ${GENERATED}/nethash.cpp
  DEPENDS ${GENERATED}/protocol.h
  WORKING_DIRECTORY ${TEEWORLDS_SRC})

file(GLOB ENGINE_SOURCES
  ${TEEWORLDS_SRC}/src/base/*.c
  ${TEEWORLDS_SRC}/src/engine/shared/*.cpp
  ${TEEWORLDS_SRC}/src/engine/server/*.cpp
  ${TEEWORLDS_SRC}/src/engine/external/json-parser/*.c
  ${TEEWORLDS_SRC}/src/engine/external/md5/*.c)
file(GLOB GAME_SOURCES ${TEEWORLDS_SRC}/src/game/*.cpp)
file(GLOB_RECURSE GAME_SERVER_SOURCES ${TEEWORLDS_SRC}/src/game/server/*.cpp)

add_library(teeworlds OBJECT
  ${ENGINE_SOURCES} ${GAME_SOURCES} ${GAME_SERVER_SOURCES}
  ${GENERATED}/protocol.h ${GENERATED}/protocol.cpp ${GENERATED}/nethash.cpp
  ${GENERATED}/server_data.h ${GENERATED}/server_data.cpp)
target_include_directories(teeworlds PUBLIC ${TEEWORLDS_SRC}/src ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(teeworlds PUBLIC ZLIB::ZLIB)
target_compile_options(teeworlds PRIVATE -w)
# The library supplies its own entry point.
set_source_files_properties(${TEEWORLDS_SRC}/src/engine/server/server.cpp
  PROPERTIES COMPILE_DEFINITIONS main=teeworlds_server_main)

add_library(arena-ctf SHARED
  ../common/map.cpp game.cpp live.cpp map_file.cpp match.cpp policy.cpp vector.cpp)
target_link_libraries(arena-ctf PRIVATE teeworlds Threads::Threads ZLIB::ZLIB)
target_compile_options(arena-ctf PRIVATE -Wall -Wno-class-memaccess)
install(TARGETS arena-ctf LIBRARY DESTINATION lib)
