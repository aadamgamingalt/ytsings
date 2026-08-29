cmake_minimum_required(VERSION 3.20)
project(ytsings_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# vcpkg toolchain handles finding these
find_package(SndFile CONFIG REQUIRED)
find_package(rubberband CONFIG REQUIRED)
find_package(mp3lame CONFIG REQUIRED)

add_executable(audio_engine audio_engine.cpp)

target_link_libraries(audio_engine PRIVATE
    SndFile::sndfile
    rubberband::rubberband
    mp3lame::mp3lame
)

if(WIN32)
    target_link_options(audio_engine PRIVATE /SUBSYSTEM:CONSOLE)
endif()
