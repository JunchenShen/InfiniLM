import json
from pathlib import Path

from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


def _load_waveform(source, rate):
    from transformers.audio_utils import load_audio

    try:
        return load_audio(source, sampling_rate=rate, timeout=30, backend="soundfile")
    except ValueError as exc:
        # The Mars image ships Transformers 5.20.2, before the SoundFile backend.
        if not str(exc).startswith("Unknown backend 'soundfile'"):
            raise
    return load_audio(source, sampling_rate=rate, timeout=30, backend="torchaudio")


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    def __init__(self, model_dir_path):
        import torch
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            model_dir_path, local_files_only=True
        )
        self.tokenizer = self.processor.tokenizer
        self.image_token_id = self.processor.image_token_id
        self.audio_token_id = self.processor.audio_token_id
        config = json.loads((Path(model_dir_path) / "config.json").read_text())
        self.pixel_dtype = getattr(torch, config.get("dtype") or config["torch_dtype"])
        self.position_limit = config["vision_config"]["mm_posemb_size"]

    def apply_chat_template(
        self, conversation, add_generation_prompt=False, tokenize=True, **kwargs
    ):
        media_types = {
            "image_url": "image",
            "audio_url": "audio",
            "input_audio": "audio",
        }
        messages = []
        for message in conversation:
            content = message["content"]
            if isinstance(content, list):
                content = [
                    {"type": media_types[item["type"]]}
                    if item.get("type") in media_types
                    else item
                    for item in content
                ]
            messages.append({**message, "content": content})
        return self.processor.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors=None,
        **kwargs,
    ):
        if videos:
            raise NotImplementedError("Gemma4 Unified video input is unsupported")
        if not images and not audios:
            return super().__call__(prompt, return_tensors=return_tensors, **kwargs)

        audio_inputs = {}
        if audios:
            extractor = self.processor.feature_extractor
            if self.audio_token_id is None or extractor is None:
                raise ValueError(
                    "This Gemma4 Unified configuration does not support audio"
                )
            rate = extractor.sampling_rate
            if kwargs.get("sampling_rate", rate) != rate and any(
                not isinstance(source, str) for source in audios
            ):
                raise ValueError(f"Predecoded audio must be sampled at {rate} Hz")
            waveforms = [_load_waveform(source, rate) for source in audios]
            if any(waveform.ndim != 1 or not waveform.size for waveform in waveforms):
                raise ValueError("Audio input requires non-empty mono waveforms")
            audio_inputs = {"audio": waveforms, "sampling_rate": rate}
        return self.processor(
            text=prompt,
            images=images or None,
            add_special_tokens=False,
            return_tensors=return_tensors or "pt",
            **(kwargs | audio_inputs),
        )

    @staticmethod
    def _token_spans(ids, token_id):
        spans = []
        start = None
        for index, token in enumerate(ids):
            if token == token_id:
                if start is None:
                    start = index
            elif start is not None:
                spans.append((start, index))
                start = None
        if start is not None:
            spans.append((start, len(ids)))
        return spans

    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        entries = []
        for token, ids in (
            (self.image_token_id, image_ids),
            (self.audio_token_id, audio_ids),
        ):
            spans = self._token_spans(prompt_token_ids, token)
            ids = ids or []
            if len(spans) != len(ids):
                raise ValueError(
                    "Gemma4 Unified media count disagrees with token spans"
                )
            entries.extend(
                {"start_index": start, "identifier": identifier}
                for (start, _), identifier in zip(spans, ids)
            )
        return sorted(entries, key=lambda entry: entry["start_index"])

    def build_model_inputs(self, scheduler_output, *args, **kwargs):
        inputs = super().build_model_inputs(scheduler_output, *args, **kwargs)
        if not scheduler_output.is_prefill:
            return inputs

        [request] = scheduler_output.scheduled_requests
        processed = request.processed_inputs
        if processed is None or not (
            "pixel_values" in processed or "input_features" in processed
        ):
            return inputs
        if not isinstance(scheduler_output, StaticSchedulerOutput):
            raise ValueError("Gemma4 Unified media prefill requires a static cache")
        if scheduler_output.prefix_hit_len or inputs["input_ids"].numel() != len(
            request.prompt_token_ids
        ):
            raise ValueError("Gemma4 Unified media requires a complete prefill")

        if "pixel_values" in processed:
            inputs.update(self._build_image_inputs(processed, request.prompt_token_ids))
        if "input_features" in processed:
            inputs.update(self._build_audio_inputs(processed, request.prompt_token_ids))
        return inputs

    def _build_image_inputs(self, processed, prompt_token_ids):
        import torch

        from .. import _core as core

        spans = self._token_spans(prompt_token_ids, self.image_token_id)
        pixels = processed["pixel_values"]
        positions = processed["image_position_ids"]
        if len(spans) != len(pixels) or len(spans) != len(positions):
            raise ValueError("Gemma4 Unified image tensors and spans disagree")

        # The patch projection is per row, so padding can be removed before
        # transfer. The official checkpoint casts pixels to the model dtype.
        inputs = {"pixel_values": [], "image_position_ids": []}
        for (start, end), patches, coords in zip(spans, pixels, positions):
            valid = (coords >= 0).all(dim=-1)
            positions = coords[valid]
            if (
                len(positions) != end - start
                or torch.any(positions >= self.position_limit)
                or torch.any(coords[~valid] != -1)
            ):
                raise ValueError(
                    "Gemma4 Unified invalid patch coordinates or token span"
                )
            inputs["pixel_values"].append(
                core.from_torch(patches[valid].to(self.pixel_dtype))
            )
            inputs["image_position_ids"].append(
                core.from_torch(positions.to(torch.int64))
            )
        inputs["visual_token_ranges"] = [value for span in spans for value in span]
        return inputs

    def _build_audio_inputs(self, processed, prompt_token_ids):
        import torch

        from .. import _core as core

        spans = self._token_spans(prompt_token_ids, self.audio_token_id)
        features = processed["input_features"]
        mask = processed["input_features_mask"]
        if (
            features.ndim != 3
            or mask.shape != features.shape[:2]
            or mask.dtype != torch.bool
            or len(spans) != features.size(0)
        ):
            raise ValueError("Gemma4 Unified audio tensors and spans disagree")

        clips = []
        for (start, end), frames, valid in zip(spans, features, mask):
            frames = frames[valid]
            if len(frames) != end - start:
                raise ValueError("Gemma4 Unified valid audio frames and spans disagree")
            clips.append(core.from_torch(frames.to(self.pixel_dtype)))
        return {
            "audio_features": clips,
            "audio_token_ranges": [value for span in spans for value in span],
        }
