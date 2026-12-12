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

## Model and input contract

This branch targets the single-device, batch-one, eager static-cache path of `google/gemma-4-12B-it` (revision `43c9d014b231474fa7212dbb48a762566c2b255d`). The reference is [Transformers 5.23.0, modeling_gemma4_unified.py](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py). The processor uses the checkpoint template and tokenizer. Media prefill requires the complete prompt with prefix caching disabled.

| Reference | InfiniLM mapping |
| --- | --- |
| `Gemma4UnifiedVisionEmbedder` | The processor strips padded rows. Each image passes floating patches `[P, 6912]` and int64 `(x, y)` coordinates `[P, 2]` to `ImageProjection`. It applies LayerNorm, biased projection, LayerNorm, the two position embeddings, LayerNorm, unscaled RMSNorm and the final projection. The augmented GEMM accumulates the bias before rounding. |
| `Gemma4UnifiedMultimodalEmbedder` | Each 16 kHz clip supplies valid waveform frames `[F, 640]` to `AudioProjection` for unscaled RMSNorm and a bias-free linear projection. Audio files and inline WAV data use the optional audio dependencies. |
| `Gemma4UnifiedModel` | Both projections produce model-dtype rows of width 3840. The engine replaces the corresponding half-open placeholder spans in a single decoder input. Each modality uses a flat list of ordered start/end pairs. Missing metadata, overlapping spans and row-count mismatches fail before attention. |
| `Gemma4UnifiedTextAttention` and `create_masks_for_vision_model` | Full attention is causal and shares the K/V projection. Sliding attention permits future patches of the same image and enforces the 1024-token lower bound. Audio stays causal. The per-forward masks are shared by layer type on the device. For a single query, slicing the KV cache already enforces visibility. |
| `Gemma4UnifiedForConditionalGeneration` | The checkpoint remapper removes the language-model prefix and binds the final vision projection under the image embedder. The language head reuses the token embedding weight. BF16 and FP32 are supported. |

## Regression checks

Run the following checks with an existing MetaX build and the same precision for the model and reference outputs. Set `GEMMA4_UNIFIED_MODEL` to the checkpoint directory and point the following variables at local fixtures.

| Variable | Input |
| --- | --- |
| `GEMMA4_UNIFIED_REFERENCE` | JSONL with the 20 prompts from `test/models/gemma4_unified/text_prompts.json`, input IDs and greedy token IDs |
| `GEMMA4_UNIFIED_WINDOW_REFERENCE` | JSON with input IDs crossing the sliding window and generated IDs |
| `GEMMA4_UNIFIED_IMAGE_REFERENCE` | JSONL with image filenames, prompts, positions, hashes and token IDs |
| `GEMMA4_UNIFIED_AUDIO_REFERENCE` | JSONL with message content, frame masks, hashes, token types and token IDs |

Place media beside the corresponding JSONL. The fixtures use eager Hugging Face generation with sampling disabled and a budget of eight new tokens for short inputs. Tests needing missing paths skip, so check the skip summary before reporting results.

```sh
python -m pytest -q -rs -s test/models/gemma4_unified
```

The C500 development fixtures include two strict comparisons that previously diverged from Transformers. BF16 double-image generation first differs at token five. An additional image-plus-audio prompt differs at token two in BF16 and token three in FP32. Both comparisons remain enabled. C550 acceptance requires the organizer's fixtures, device checks and benchmark.
