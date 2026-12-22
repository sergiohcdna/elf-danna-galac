#!/usr/bin/env bash
# Compile CRPropa inside the active pixi environment (run it with: pixi run build-crpropa).
#
# Optional environment variables:
#   CRPROPA_VERSION   git tag or branch to build (default set in pixi.toml: 3.3.1)
#   BUILD_JOBS        number of parallel compile jobs (default: all cores)
#   SIMD_EXTENSIONS   none | native | avx | avx+fma (default: none on Apple Silicon, native on Linux)
#   CRPROPA_TESTS     set to 1 to run CRPropa's test suite after building
#   DOWNLOAD_DATA     ON (default) downloads CRPropa's interaction tables; OFF if you copy them yourself
set -euo pipefail

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "CONDA_PREFIX is not set: run this script through 'pixi run build-crpropa'." >&2
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${ROOT}/.pixi/crpropa-src"
BUILD="${ROOT}/.pixi/crpropa-build"
VERSION="${CRPROPA_VERSION:-3.3.1}"

OS="$(uname -s)"
if [[ "${OS}" == "Darwin" ]]; then
    JOBS="${BUILD_JOBS:-$(sysctl -n hw.ncpu)}"
    SIMD="${SIMD_EXTENSIONS:-none}"   # avx/native flags are x86-only; Apple clang uses NEON automatically
else
    JOBS="${BUILD_JOBS:-$(nproc)}"
    SIMD="${SIMD_EXTENSIONS:-native}"
fi

# ---- get the sources ---------------------------------------------------------------
if [[ ! -d "${SRC}/.git" ]]; then
    git clone --depth 1 --branch "${VERSION}" https://github.com/CRPropa/CRPropa3.git "${SRC}"
else
    echo "Using existing CRPropa sources in ${SRC} (delete that folder to fetch them again)"
fi

PY="${CONDA_PREFIX}/bin/python"
SITE_PACKAGES="$("${PY}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
PY_INCLUDE="$("${PY}" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
NUMPY_INCLUDE="$("${PY}" -c 'import numpy; print(numpy.get_include())')"

CMAKE_ARGS=(
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_PREFIX_PATH="${CONDA_PREFIX}"
    -DCMAKE_INSTALL_PREFIX="${CONDA_PREFIX}"
    -DPython_EXECUTABLE="${PY}"
    -DPython_INCLUDE_DIR="${PY_INCLUDE}"
    -DPython_NumPy_INCLUDE_DIR="${NUMPY_INCLUDE}"
    -DPython_INSTALL_PACKAGE_DIR="${SITE_PACKAGES}"
    -DENABLE_PYTHON=ON
    -DENABLE_SWIG_BUILTIN=ON
    -DENABLE_OPENMP=ON
    -DENABLE_HDF5=ON
    -DENABLE_TESTING=ON
    -DENABLE_GIT=ON
    -DBUILD_DOC=OFF
    -DDOWNLOAD_DATA="${DOWNLOAD_DATA:-ON}"
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5   # bundled googletest still asks for an old CMake; needed with CMake 4
    -DSIMD_EXTENSIONS="${SIMD}"
)

if [[ "${OS}" == "Darwin" ]]; then
    # CRPropa only passes the OpenMP flags when compiling, so libomp (llvm-openmp from conda-forge)
    # must also be added to the linker flags of the library, the python module and the tests
    OMP_LINK="-L${CONDA_PREFIX}/lib -lomp -Wl,-rpath,${CONDA_PREFIX}/lib"
    CMAKE_ARGS+=(
        -DOpenMP_C_FLAGS="-fopenmp -I${CONDA_PREFIX}/include"
        -DOpenMP_CXX_FLAGS="-fopenmp -I${CONDA_PREFIX}/include"
        -DOpenMP_C_LIB_NAMES=omp
        -DOpenMP_CXX_LIB_NAMES=omp
        -DOpenMP_omp_LIBRARY="${CONDA_PREFIX}/lib/libomp.dylib"
        -DCMAKE_SHARED_LINKER_FLAGS="${OMP_LINK}"
        -DCMAKE_MODULE_LINKER_FLAGS="${OMP_LINK}"
        -DCMAKE_EXE_LINKER_FLAGS="${OMP_LINK}"
    )
fi

cmake -S "${SRC}" -B "${BUILD}" "${CMAKE_ARGS[@]}"
cmake --build "${BUILD}" -j "${JOBS}"
cmake --install "${BUILD}"

if [[ "${CRPROPA_TESTS:-0}" == "1" ]]; then
    ctest --test-dir "${BUILD}" --output-on-failure --repeat until-pass:3
fi

"${PY}" - <<'EOF'
import crpropa
print("CRPropa installed:", crpropa.g_GIT_DESC)
print("Module location:", crpropa.__file__)
EOF
