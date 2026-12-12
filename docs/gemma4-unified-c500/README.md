# MetaX C500 build inputs for Gemma 4 Unified

The C500 build needs the [MetaX InfiniOps patch](infiniops-metax.patch). It adds a native Tanh provider and makes the upstream scalar Mul compute with an FP32 scalar for BF16 and FP16 inputs, keeping the rounding order used by Gemma logit softcapping. Apply it to the pinned InfiniOps revision `c81cd47117ca87bc7675c18117bb43eb25301670` from the root of a fresh recursive checkout.

```sh
git submodule update --init --recursive
ops=third_party/InfiniCore/submodules/InfiniOps
patch="$(pwd)/docs/gemma4-unified-c500/infiniops-metax.patch"
git -C "$ops" apply --check "$patch"
git -C "$ops" apply "$patch"
```

When building the C500 InfiniOps SDK, set the CMake option `INFINI_OPS_OPS` to the absolute path of the [operator selection file](ops.json). Build InfiniLM against that SDK. The repository keeps the upstream submodule revisions so that the development branch can be pushed and cloned from a single InfiniLM fork.
