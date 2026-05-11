cmake_minimum_required(VERSION 3.15)
project(replication-package)

include(FetchContent)
FetchContent_Declare(
    blas_baseliner
    GIT_REPOSITORY https://github.com/comeyrd/blas-baseliner-benchmark.git
    GIT_TAG        v1.0
)

FetchContent_MakeAvailable(blas_baseliner)