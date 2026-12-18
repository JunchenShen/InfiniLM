# Gemma 4 Unified on Mars

The Mars build targets a single HPCC device. The test host reports Mars X203,
HPCC 3.8.2.5 and PyTorch 2.10.0+mars3.8.2.2. Use the native device name
`mars`. PyTorch exposes the same GPU through its CUDA-compatible API.
The [MetaX input contract](../gemma4-unified-c500/README.md) still applies.

## SDK

Start with the pinned InfiniRT and InfiniOps submodules. Set `HPCC_PATH`
to the HPCC installation and put the HPCC compiler, OpenMPI and runtime
libraries on the build and runtime paths. Use one isolated `INFINI_ROOT`.
On distributions that install to `lib64`, make sure the SDK consumer can
resolve the installed libraries.

Build InfiniRT with `WITH_MARS=ON` and `WITH_CPU=ON` for host buffers.
The pinned InfiniCCL has no Mars collective backend. Build it with
`AUTO_DETECT_DEVICES=OFF` and `WITH_OMPI=ON` for linking. This configuration
covers one rank only.

Apply the Mars patch to InfiniOps `6d7d280180d10533698ec0bc5e98d907eb08b1f7`.
The patch instantiates the shared CUDA-style providers for Argmax, LayerNorm,
Linear, Matmul, Tril and Triu on Mars. Tanh and scalar Mul follow the
existing MetaX patch, with scalar multiplication performed before rounding
to the output type. The selection file declares additional APIs used by
other model sources without claiming native implementations for them.

```bash
ops="$PWD/third_party/InfiniCore/submodules/InfiniOps"
docs="$PWD/docs/gemma4-unified-mars"
git -C "$ops" apply --check "$docs/infiniops-mars.patch"
git -C "$ops" apply "$docs/infiniops-mars.patch"
cmake -S "$ops" -B "$BUILD/InfiniOps" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
  -DCMAKE_CXX_COMPILER="$ops/scripts/htcc_wrapper.sh" \
  -DCMAKE_C_COMPILER="$ops/scripts/htcc_wrapper.sh" \
  -DINFINI_RT_ROOT="$INFINI_ROOT" -DINFINI_OPS_OPS="$docs/ops-mars.json" \
  -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$JSON_SOURCE" \
  -DWITH_MARS=ON -DWITH_CPU=OFF -DWITH_TORCH=OFF -DWITH_LINKED=OFF \
  -DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON -DGENERATE_PYTHON_BINDINGS=OFF
grep -qx WITH_MARS:BOOL=ON "$BUILD/InfiniOps/CMakeCache.txt" &&
grep -qx WITH_CPU:BOOL=OFF "$BUILD/InfiniOps/CMakeCache.txt" &&
cmake --build "$BUILD/InfiniOps" --parallel 12 &&
cmake --install "$BUILD/InfiniOps"
```

Here `BUILD` is a fresh build directory and `JSON_SOURCE` points to the
extracted nlohmann/json 3.12.0 source. Specifying the compiler before
CMake initializes C++ avoids a cache reset on this pinned revision.

## InfiniLM

Point `PYBIND11_INCLUDE` and `PYTHON_INCLUDE_DIR` at the active Python
headers. Match the C++ ABI to the SDK and PyTorch. On the test host it is 1.

```bash
export INFINILM_CXX11_ABI=1
xmake f -y -m release --cxx11-abi=1 --includedirs="$HPCC_PATH/include" --linkdirs="$HPCC_PATH/lib"
xmake build -j 12 _infinilm
python -m pip wheel --no-deps --no-build-isolation --wheel-dir "$BUILD/wheels" .
```

Use the resulting wheel and the matching SDK for all checks. Set the
[model and regression fixture paths](../gemma4-unified-c500/README.md)
and run the strict comparisons with the explicit device selection below.

```bash
GEMMA4_UNIFIED_DEVICE=mars python -m pytest -q -rs -s test/models/gemma4_unified
```

The device fixture defaults to MetaX and checks all 677 named weights
against the requested accelerator. Record the Transformers version and
device for each set of references. The vendor Python 3.10 environment
uses Transformers 5.20.2. Historical C500 fixtures were generated with
5.23.0. Keep the two sets separate.
