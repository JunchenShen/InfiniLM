import json
from pathlib import Path

from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    def __init__(self, model_dir_path):
        import torch
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            model_dir_path, local_files_only=True
        )
        self.tokenizer = self.processor.tokenizer
        self.image_token_id = self.processor.image_token_id
        config = json.loads((Path(model_dir_path) / "config.json").read_text())
        self.pixel_dtype = getattr(torch, config.get("dtype") or config["torch_dtype"])
        self.position_limit = config["vision_config"]["mm_posemb_size"]

    def apply_chat_template(
        self, conversation, add_generation_prompt=False, tokenize=True, **kwargs
    ):
        messages = []
        for message in conversation:
            content = message["content"]
            if isinstance(content, list):
                content = [
                    {"type": "image"} if item.get("type") == "image_url" else item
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
        if videos or audios:
            raise NotImplementedError(
                "Gemma4 Unified currently accepts text and images"
            )
        if not images:
            return super().__call__(prompt, return_tensors=return_tensors, **kwargs)
        return self.processor(
            text=prompt,
            images=images,
            add_special_tokens=False,
            return_tensors=return_tensors or "pt",
            **kwargs,
        )

    def _image_spans(self, ids):
        spans = []
        for index, token in enumerate(ids):
            if token == self.image_token_id:
                if spans and spans[-1][1] == index:
                    start, _ = spans[-1]
                    spans[-1] = (start, index + 1)
                else:
                    spans.append((index, index + 1))
        return spans

    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        spans = self._image_spans(prompt_token_ids)
        image_ids = image_ids or []
        if len(spans) != len(image_ids):
            raise ValueError("Gemma4 Unified image count disagrees with token spans")
        return [
            {"start_index": start, "identifier": image_id}
            for (start, _), image_id in zip(spans, image_ids)
        ]

    def build_model_inputs(self, scheduler_output, *args, **kwargs):
        inputs = super().build_model_inputs(scheduler_output, *args, **kwargs)
        if not scheduler_output.is_prefill:
            return inputs

        [request] = scheduler_output.scheduled_requests
        processed = request.processed_inputs
        if processed is None or "pixel_values" not in processed:
            return inputs
        if not isinstance(scheduler_output, StaticSchedulerOutput):
            raise ValueError("Gemma4 Unified image prefill requires a static cache")
        if scheduler_output.prefix_hit_len or inputs["input_ids"].numel() != len(
            request.prompt_token_ids
        ):
            raise ValueError("Gemma4 Unified images require a complete prefill")

        import torch

        from .. import _core as core

        spans = self._image_spans(request.prompt_token_ids)
        pixels = processed["pixel_values"]
        positions = processed["image_position_ids"]
        if len(spans) != len(pixels) or len(spans) != len(positions):
            raise ValueError("Gemma4 Unified image tensors and spans disagree")

        # The patch projection is per row, so padding can be removed before
        # transfer. The official checkpoint casts pixels to the model dtype.
        inputs["pixel_values"] = []
        inputs["image_position_ids"] = []
        for (start, end), patches, coords in zip(spans, pixels, positions):
            valid = (coords >= 0).all(dim=-1)
            if (
                int(valid.sum()) != end - start
                or torch.any(coords[valid] >= self.position_limit)
                or torch.any(coords[~valid] != -1)
            ):
                raise ValueError(
                    "Gemma4 Unified invalid patch coordinates or token span"
                )
            inputs["pixel_values"].append(
                core.from_torch(patches[valid].to(self.pixel_dtype))
            )
            inputs["image_position_ids"].append(
                core.from_torch(coords[valid].to(torch.int64))
            )
        inputs["visual_token_ranges"] = [value for span in spans for value in span]
        return inputs
