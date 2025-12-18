# engine_registry.py

from dataclasses import dataclass
from typing import Dict, Optional, List, Literal

Modality = Literal[
    "text_to_video",
    "image_to_video",
    "text_to_image",
    "image_to_mesh",
]

Quality = Literal["draft", "standard", "mega"]


@dataclass
class EngineConfig:
    id: str
    type: Literal["video", "image", "mesh"]
    modality: Modality
    provider: Literal["local_comfy", "remote_api"]
    workflow_file: str
    checkpoint: Optional[str] = None
    min_duration_sec: int = 1
    max_duration_sec: int = 30
    supports_character_consistency: bool = False
    quality_tier: Quality = "standard"
    notes: str = ""


@dataclass
class ClipRequirements:
    clip_id: str
    modality: Modality
    duration_sec: Optional[int] = None
    needs_character_consistency: bool = False
    quality: Quality = "standard"

    # branching
    next_clip_id: Optional[str] = None
    on_success_clip_id: Optional[str] = None
    on_fail_clip_id: Optional[str] = None


ENGINES: Dict[str, EngineConfig] = {
    "wan2_2_t2v_rapid": EngineConfig(
        id="wan2_2_t2v_rapid",
        type="video",
        modality="text_to_video",
        provider="local_comfy",
        workflow_file="video_wan2_2_14B_t2v.json",
        checkpoint="wan2.2-t2v-rapid-aio.safetensors",
        min_duration_sec=2,
        max_duration_sec=30,
        supports_character_consistency=True,
        quality_tier="standard",
        notes="WAN 2.2 Rapid AIO T2V",
    ),
    "wan2_2_t2v_mega_v12": EngineConfig(
        id="wan2_2_t2v_mega_v12",
        type="video",
        modality="text_to_video",
        provider="local_comfy",
        workflow_file="video_wan2_2_14B_t2v.json",
        checkpoint="wan2.2-rapid-mega-aio-nsfw-v12.1.safetensors",
        min_duration_sec=2,
        max_duration_sec=30,
        supports_character_consistency=True,
        quality_tier="mega",
        notes="WAN 2.2 MEGA AIO v12.1",
    ),
    "wan2_2_i2v_rapid": EngineConfig(
        id="wan2_2_i2v_rapid",
        type="video",
        modality="image_to_video",
        provider="local_comfy",
        workflow_file="video_wan2_2_14B_i2v.json",
        checkpoint="wan2.2-i2v-rapid-aio.safetensors",
        min_duration_sec=2,
        max_duration_sec=30,
        supports_character_consistency=True,
        quality_tier="standard",
        notes="WAN 2.2 Rapid AIO I2V",
    ),
    "flux1_dev_t2i": EngineConfig(
        id="flux1_dev_t2i",
        type="image",
        modality="text_to_image",
        provider="local_comfy",
        workflow_file="flux_dev_full_text_to_image.json",
        checkpoint="flux1-dev.safetensors",
        supports_character_consistency=True,
        quality_tier="standard",
        notes="FLUX.1-dev T2I",
    ),
    "hunyuan3d_i2m": EngineConfig(
        id="hunyuan3d_i2m",
        type="mesh",
        modality="image_to_mesh",
        provider="local_comfy",
        workflow_file="hunyuan3d_image_to_mesh.json",
        checkpoint=None,
        min_duration_sec=0,
        max_duration_sec=0,
        supports_character_consistency=True,
        quality_tier="standard",
        notes="Hunyuan3D-2.1 Image→Mesh",
    ),
}


def select_engine(
    clip: ClipRequirements,
    allowed_providers: Optional[list[str]] = None,
) -> Optional[EngineConfig]:
    candidates: List[EngineConfig] = []

    for cfg in ENGINES.values():
        if cfg.modality != clip.modality:
            continue
        if allowed_providers is not None and cfg.provider not in allowed_providers:
            continue

        if clip.duration_sec is not None and cfg.max_duration_sec > 0:
            if clip.duration_sec < cfg.min_duration_sec:
                continue
            if clip.duration_sec > cfg.max_duration_sec:
                continue

        if clip.needs_character_consistency and not cfg.supports_character_consistency:
            continue

        candidates.append(cfg)

    if not candidates:
        return None

    def score(c: EngineConfig) -> int:
        if c.quality_tier == "mega":
            return 3
        if c.quality_tier == "standard":
            return 2
        return 1

    if clip.quality == "mega":
        mega = [c for c in candidates if c.quality_tier == "mega"]
        if mega:
            return mega[0]

    candidates.sort(key=score, reverse=True)
    return candidates[0]
