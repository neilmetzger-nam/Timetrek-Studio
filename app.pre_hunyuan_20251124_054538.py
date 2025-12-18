import json
import random
import os
import re
from pathlib import Path
from typing import Dict

import requests
import streamlit as st
from openai import OpenAI

# ------------------------------------------------------------
# Config & setup
# ------------------------------------------------------------

BASE_DIR = Path("/opt/timetrek")
CLIPS_DIR = BASE_DIR / "clips"
DIRECTOR_DIR = BASE_DIR / "director_presets"
CEFR_DIR = BASE_DIR / "cefr"

RUNPOD_API_URL = "https://e1dubhdk3jetn4-8288.proxy.runpod.net"

CLIPS_DIR.mkdir(parents=True, exist_ok=True)
DIRECTOR_DIR.mkdir(parents=True, exist_ok=True)
CEFR_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Engine registry: what TimeTrek can target
# ------------------------------------------------------------

ENGINE_REGISTRY: Dict[str, dict] = {
    "wan25_api_t2v": {
        "label": "WAN 2.5 API — text → video",
        "mode": "video",
        "workflow_template": "Wan_TT_Base",
        "notes": (
            "Uses WanTextToVideoApi (cloud). This is the ONLY engine currently wired "
            "to /render on the RunPod worker."
        ),
        "expected_output_ext": ".mp4",
    },
    "hunyuan_i2v_local": {
        "label": "Hunyuan 1.5 I2V — image → video (local)",
        "mode": "video",
        "workflow_template": "HYITV",
        "notes": (
            "Local Hunyuan 1.5 image-to-video workflow on RunPod using the HYITV "
            "ComfyUI template."
        ),
        "expected_output_ext": ".mp4",   
     },
    "wan22_rapid_t2v": {
        "label": "WAN 2.2 Rapid AIO — text → video (checkpoint)",
        "mode": "video",
        "workflow_template": "video_wan2_2_14B_t2v",
        "notes": (
            "Local WAN 2.2 Rapid AIO checkpoint on RunPod. Metadata only for now; "
            "wiring comes after Comfy workflows are finalized."
        ),
        "expected_output_ext": ".mp4",
    },
    "flux1_dev_t2i": {
        "label": "Flux 1-dev — text → image",
        "mode": "image",
        "workflow_template": "flux_dev_full_text_to_image",
        "notes": (
            "High-quality text → image. Metadata only for now; image workflows will "
            "be added later."
        ),
        "expected_output_ext": ".png",
    },
}

DEFAULT_ENGINE_KEY = "wan25_api_t2v"

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

CEFR_LEVEL_ORDER = {
    "A1": 1,
    "A2": 2,
    "B1": 3,
    "B2": 4,
    "C1": 5,
    "C2": 6,
}


def load_cefr_for_language(lang: str) -> dict:
    """Load CEFR data for a given learning language code (e.g., 'en', 'ja')."""
    path = CEFR_DIR / f"{lang}.json"
    if not path.exists():
        return {"language": lang, "items": []}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"language": lang, "items": []}


def mark_cefr_items_taught(lang: str, phrases: list[str]) -> None:
    """Mark CEFR items as taught if their text matches any of the given phrases."""
    if not phrases:
        return
    path = CEFR_DIR / f"{lang}.json"
    data = load_cefr_for_language(lang)
    items = data.get("items", [])
    if not items:
        return

    phrase_set = {p.strip().casefold() for p in phrases if p.strip()}
    changed = False

    for item in items:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        if text.casefold() in phrase_set and not item.get("taught", False):
            item["taught"] = True
            changed = True

    if changed:
        try:
            with path.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


def resolve_cefr_items_for_phrases(lang: str, phrases: list[str]) -> list[dict]:
    """Return CEFR item metadata for phrases that match CEFR items."""
    data = load_cefr_for_language(lang)
    items = data.get("items", [])
    if not items or not phrases:
        return []

    result = []
    for phrase in phrases:
        p = phrase.strip()
        if not p:
            continue
        match = None
        for item in items:
            text = str(item.get("text", "")).strip()
            if text and text.casefold() == p.casefold():
                match = item
                break
        if match:
            result.append(
                {
                    "text": match.get("text"),
                    "romanization": match.get("romanization"),
                    "level": match.get("level"),
                    "topics": match.get("topics", []),
                    "id": match.get("id"),
                }
            )
    return result


def cefr_checks_for_phrases(
    lang: str, clip_level: str, phrases: list[str]
) -> list[dict]:
    """Check level alignment for each phrase."""
    data = load_cefr_for_language(lang)
    items = data.get("items", [])
    if not items or not phrases:
        return []

    item_index = {}
    for item in items:
        text = str(item.get("text", "")).strip()
        if text:
            item_index[text.casefold()] = item

    clip_level_rank = CEFR_LEVEL_ORDER.get(clip_level, None)

    checks = []
    for phrase in phrases:
        p = phrase.strip()
        if not p:
            continue
        key = p.casefold()
        item = item_index.get(key)
        if not item:
            checks.append(
                {
                    "phrase": p,
                    "status": "unknown",
                    "item_level": None,
                    "message": "Not found in CEFR data for this language.",
                }
            )
            continue

        item_level = item.get("level")
        item_rank = CEFR_LEVEL_ORDER.get(item_level, None)

        if clip_level_rank is None or item_rank is None:
            status = "found"
            message = f"Found in CEFR data at level {item_level}."
        else:
            if item_rank <= clip_level_rank:
                status = "in_range"
                message = (
                    f"Level {item_level} – within or below clip CEFR {clip_level}."
                )
            else:
                status = "above_level"
                message = (
                    f"Level {item_level} – above clip CEFR {clip_level} "
                    "(warning only)."
                )

        checks.append(
            {
                "phrase": p,
                "status": status,
                "item_level": item_level,
                "message": message,
                "topics": item.get("topics", []),
            }
        )

    return checks


# ------------------------------------------------------------
# Director presets ("Director's Bible")
# ------------------------------------------------------------

DEFAULT_DIRECTORS = {
    "Studio Default": {
        "camera_movement": "Slow cinematic dolly, gentle parallax, minimal shake.",
        "color_grade": "Neutral cinematic, slightly warm highlights, deep but clean shadows.",
        "lens_style": "35mm lens look, shallow depth of field on characters.",
        "lighting_style": "Soft directional key light, subtle rim light, natural ambient fill.",
        "mood": "Optimistic, inviting, gently dramatic.",
    },
    "Peter Jackson": {
        "camera_movement": "Epic sweeping crane and dolly shots, wide establishing views.",
        "color_grade": "Rich high-contrast fantasy, warm skin tones, cool distant mountains.",
        "lens_style": "Mix of wide lenses for grandeur and medium shots for character focus.",
        "lighting_style": "Golden hour glows, volumetric light through atmosphere.",
        "mood": "Mythic, adventurous, heroic scale.",
    },
    "Quentin Tarantino": {
        "camera_movement": "Deliberate, stylized tracking shots, occasional snap zooms.",
        "color_grade": "Punchy colors, strong contrast, retro film vibes.",
        "lens_style": "Medium lenses, sometimes slightly wide for stylized perspective.",
        "lighting_style": "Hard light, bold shadows, neon and practicals emphasized.",
        "mood": "Tense, playful, stylish, slightly surreal.",
    },
    "Ken Burns": {
        "camera_movement": "Slow pans and zooms across still or minimal motion scenes.",
        "color_grade": "Soft, documentary style, slightly desaturated.",
        "lens_style": "Neutral lens look, everything in comfortable focus.",
        "lighting_style": "Even, natural, unobtrusive lighting.",
        "mood": "Reflective, historical, educational.",
    },
}


def load_director_presets():
    presets = DEFAULT_DIRECTORS.copy()
    for path in DIRECTOR_DIR.glob("*.json"):
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            name = data.get("name") or path.stem
            presets[name] = data.get("profile", {})
        except Exception:
            continue
    return presets


def save_director_preset(name: str, profile: dict):
    payload = {"name": name, "profile": profile}
    out_path = DIRECTOR_DIR / f"{name.replace(' ', '_')}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# ------------------------------------------------------------
# Comfy prompt builder (engine aware)
# ------------------------------------------------------------

def build_comfy_prompt_from_clip(clip: dict, engine_key: str) -> dict:
    """
    Build a ComfyUI graph for the selected engine.

    For now we support:
      - wan25_api_t2v  → WanTextToVideoApi (cloud) + SaveVideo
      - wan22_rapid_t2v → Yue's WAN 2.2 Rapid Mega AIO checkpoint workflow (WIP)
    """

    engine = ENGINE_REGISTRY.get(engine_key, ENGINE_REGISTRY[DEFAULT_ENGINE_KEY])

    # 1) Positive / negative prompts
    story = clip.get("story", "")

    director_profile = clip.get("director", {}).get("profile", {})
    try:
        director_text = json.dumps(director_profile, ensure_ascii=False)
    except Exception:
        director_text = str(director_profile)

    positive = (story + "\n\n" + director_text).strip()

    audio_cfg = clip.get("audio", {})
    negative_parts = []
    if not audio_cfg.get("has_spoken_audio", False):
        hint = audio_cfg.get(
            "no_speech_prompt_hint",
            "no subtitles, no on-screen text, no visible mouth movement for speech",
        )
        negative_parts.append(hint)
    negative = ", ".join([p for p in negative_parts if p])

    # 2) Technicals → dimensions, duration & seed
    technical = clip.get("technical", {})
    duration = int(technical.get("duration_sec", 5) or 5)
    seed = random.randint(0, 2**31 - 1)

    width = int(technical.get("width", 1280) or 1280)
    height = int(technical.get("height", 720) or 720)
    fps = int(technical.get("frame_rate", 16) or 16)

    # ------------------------------------------------------------------
    # Engine: WAN 2.2 Rapid AIO (Yue's Mega-V12 workflow, WIP template)
    # ------------------------------------------------------------------
    if engine_key == "wan22_rapid_t2v":
        # Rough frame count estimate from duration
        frame_count = max(8, min(64, fps * duration))

        wan_node_id = "3"
        pos_node_id = "6"
        neg_node_id = "7"
        create_video_node_id = "23"
        ksample_stage1_id = "10"
        ksample_stage2_id = "24"
        vae_decode_id = "27"
        save_node_id = "28"

        prompt = {
            wan_node_id: {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {
                    "ckpt_name": "wan2.2-rapid-mega-aio-v12.safetensors",
                },
            },
            pos_node_id: {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": positive,
                    "clip": [wan_node_id, 1],
                },
            },
            neg_node_id: {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": negative or "",
                    "clip": [wan_node_id, 1],
                },
            },
            create_video_node_id: {
                "class_type": "CreateVideo",
                "inputs": {
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "frame_count": frame_count,
                },
            },
            ksample_stage1_id: {
                "class_type": "KSamplerAdvanced",
                "inputs": {
                    "add_noise": "enable",
                    "noise_seed": seed,
                    "steps": 3,
                    "cfg": 1,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "start_at_step": 0,
                    "end_at_step": 999,
                    "return_with_leftover_noise": "disable",
                    "model": [wan_node_id, 0],
                    "positive": [pos_node_id, 0],
                    "negative": [neg_node_id, 0],
                    "latent_image": [create_video_node_id, 0],
                },
            },
            ksample_stage2_id: {
                "class_type": "KSamplerAdvanced",
                "inputs": {
                    "add_noise": "disable",
                    "noise_seed": seed,
                    "steps": 20,
                    "cfg": 1,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "start_at_step": 999,
                    "end_at_step": 10000,
                    "return_with_leftover_noise": "disable",
                    "model": [wan_node_id, 0],
                    "positive": [pos_node_id, 0],
                    "negative": [neg_node_id, 0],
                    "latent_image": [ksample_stage1_id, 0],
                },
            },
            vae_decode_id: {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": [ksample_stage2_id, 0],
                    "vae": [wan_node_id, 2],
                },
            },
            save_node_id: {
                "class_type": "SaveVideo",
                "inputs": {
                    # NOTE: These fields are based on the current SaveVideo node
                    # in this pod. We may need to tweak (video vs images) after
                    # testing and looking at Comfy's error messages.
                    "fps": fps,
                    "compress_level": 1,
                    "filename_prefix": clip.get("clip_id", "tt_clip"),
                    "format": "mp4",
                    "codec": "auto",
                    "video-preview": "",
                    # Some SaveVideo variants expect 'images', some 'video'.
                    # Provide both wired from VAEDecode for now.
                    "images": [vae_decode_id, 0],
                    "video": [vae_decode_id, 0],
                },
            },
        }

        return prompt

    # ------------------------------------------------------------------
    # Default: WAN 2.5 API (cloud) – existing working workflow
    # ------------------------------------------------------------------
    wan_node_id = "1"
    save_node_id = "2"

    prompt = {
        wan_node_id: {
            "inputs": {
                "model": "wan2.5-t2v-preview",
                "prompt": positive,
                "negative_prompt": negative,
                "size": "720p: 16:9 (1280x720)",  # matches working workflow
                "duration": duration,
                "seed": seed,
                "generate_audio": False,
                "prompt_extend": True,
                "watermark": True,
            },
            "class_type": "WanTextToVideoApi",
            "_meta": {"title": "Wan Text to Video"},
        },
        save_node_id: {
            "inputs": {
                "filename_prefix": clip.get("clip_id", "tt_clip"),
                "format": "mp4",
                "codec": "auto",
                "video-preview": "",
                "video": [wan_node_id, 0],
            },
            "class_type": "SaveVideo",
            "_meta": {"title": "Save Video"},
        },
    }

    return prompt


# ------------------------------------------------------------
# Streamlit UI setup
# ------------------------------------------------------------

st.set_page_config(page_title="Time Trek Clip Builder", layout="wide")

st.title("🚀 TimeTrek Clip Builder")
st.caption("Create CEFR-tagged cinematic training clips for RunPod / ComfyUI.")

director_presets = load_director_presets()
director_names = list(director_presets.keys())

# Shared clip metadata in session state (used by all modes)
if "clip_id" not in st.session_state:
    st.session_state["clip_id"] = "untitled_clip"

if "clip_type" not in st.session_state:
    st.session_state["clip_type"] = "flash"

if "cefr_level" not in st.session_state:
    st.session_state["cefr_level"] = "A1"

if "learning_language" not in st.session_state:
    # Language being learned (target language), not user's native language
    st.session_state["learning_language"] = "en"

if "engine_key" not in st.session_state:
    st.session_state["engine_key"] = DEFAULT_ENGINE_KEY

if "ai_breakdown" not in st.session_state:
    st.session_state["ai_breakdown"] = None

if "flash_scene_ai" not in st.session_state:
    st.session_state["flash_scene_ai"] = None

if "story_text" not in st.session_state:
    st.session_state["story_text"] = (
        "Cinematic 1612 Kyoto at dusk. A red torii gate overlooks the city. "
        "A lone samurai in blue and white hakama walks away from the camera, "
        "then turns and walks back toward the viewer."
    )

if "target_phrases_raw" not in st.session_state:
    st.session_state["target_phrases_raw"] = "Hello, my name is Echo."

if "duration_sec" not in st.session_state:
    st.session_state["duration_sec"] = 6

if "flash_role" not in st.session_state:
    st.session_state["flash_role"] = "A1"

# Convenience variables used elsewhere
clip_id = st.session_state["clip_id"]
clip_type = st.session_state["clip_type"]
cefr_level = st.session_state["cefr_level"]
learning_language = st.session_state["learning_language"]
engine_key = st.session_state["engine_key"]

# ============================
# Writer / Flash / Commit Modes
# ============================
writer_tab, flash_tab, commit_tab = st.tabs(
    [
        "Writer Mode (script → clips)",
        "Flash Scene Mode (A1–X)",
        "Edit & Commit",
    ]
)

# ============================
# Writer Mode – Script → Clip Suggestions (AI)
# ============================
with writer_tab:
    st.markdown("### Writer Mode – Script → Clip Suggestions (AI)")
    st.caption(
        "Paste a scene or page here. AI will suggest comic panels or video clips. "
        "Then you can load one into the clip editor below."
    )

    long_script = st.text_area(
        "Full scene script (for AI breakdown)",
        value=st.session_state.get("long_script", ""),
        key="long_script",
        height=160,
        help=(
            "Paste a page or mini-scene here. AI can suggest how to break it into "
            "comic panels or video clips."
        ),
    )

    breakdown_mode = st.radio(
        "AI breakdown mode",
        ["Comic book panels (images)", "Video clips"],
        index=1,
        key="breakdown_mode",
        help="Choose whether you want this scene as still images (for comics) or as video clips.",
    )

    if st.button("✨ Suggest clip breakdown", type="primary"):
        if not OPENAI_API_KEY or not openai_client:
            st.error("OPENAI_API_KEY is not set or OpenAI client is unavailable.")
        else:
            try:
                system_msg = (
                    "You help design visual storyboards for an educational game. "
                    "Given a scene script, you break it into either video shots or "
                    "comic panels, returning structured JSON only. The learning "
                    f"language is {learning_language}. Keep vocabulary roughly "
                    "within the CEFR level the user will choose later, and avoid "
                    "very advanced language unless clearly needed."
                )

                user_msg = f"""
Break the following script into a sequence of {'video clips' if 'Video' in breakdown_mode else 'comic panels'}.

Script:
{long_script}

The target (learning) language is: {learning_language}.
Do NOT include the player's native language here – focus on the learning language.

Return JSON with this structure:

{{
  "mode": "video|comic",
  "estimated_clip_count": 4,
  "clips": [
    {{
      "id": "clip_01",
      "title": "Short title of this shot/panel",
      "summary": "What happens visually in this shot/panel.",
      "suggested_duration_sec": 5,
      "visual_prompt": "Prompt for a text-to-video or text-to-image model.",
      "target_phrases": ["optional", "phrases in the learning language"] 
    }}
  ]
}}

Rules:
- Use concise titles and summaries.
- suggested_duration_sec should be between 3 and 12 for video mode.
- For comic mode, you can still provide suggested_duration_sec but it is optional.
"""

                with st.spinner("Calling OpenAI to suggest clip breakdown..."):
                    completion = openai_client.chat.completions.create(
                        model="gpt-4.1-mini",
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": system_msg},
                            {"role": "user", "content": user_msg},
                        ],
                    )

                content = completion.choices[0].message.content
                try:
                    breakdown = json.loads(content)
                except Exception:
                    breakdown = {"raw": content}

                st.session_state["ai_breakdown"] = breakdown
                st.success("AI breakdown generated.")

            except Exception as e:
                st.error(f"Error calling OpenAI: {e}")

    if st.session_state.get("ai_breakdown"):
        st.markdown("#### Suggested Clip Breakdown")
        breakdown = st.session_state["ai_breakdown"]
        st.json(breakdown)

        clips_list = breakdown.get("clips", []) if isinstance(breakdown, dict) else []
        if clips_list:
            options = [
                f"{i+1}: {c.get('title', f'Clip {i+1}')}"
                for i, c in enumerate(clips_list)
            ]
            selected_idx = st.selectbox(
                "Choose a suggested clip to load into the clip editor",
                options=list(range(len(options))),
                format_func=lambda i: options[i],
                key="ai_clip_choice",
            )

            if st.button("⬇️ Load selected AI clip into builder"):
                chosen = clips_list[selected_idx]

                summary = (
                    chosen.get("visual_prompt")
                    or chosen.get("summary")
                    or chosen.get("story_excerpt")
                    or ""
                )
                st.session_state["story_text"] = summary.strip() or st.session_state.get(
                    "story_text", ""
                )

                tps = chosen.get("target_phrases") or []
                if isinstance(tps, list):
                    st.session_state["target_phrases_raw"] = ", ".join(tps)

                dur = chosen.get("suggested_duration_sec")
                if isinstance(dur, (int, float)):
                    dur_int = max(2, min(20, int(dur)))
                    st.session_state["duration_sec"] = dur_int

                st.success(
                    f"Loaded suggested clip #{selected_idx+1} into the builder."
                )


# ============================
# Flash Scene Mode – Flash Scene Generator (AI, flash scenes only)
# ============================
with flash_tab:
    if st.session_state.get("clip_type", "flash") != "flash":
        st.info(
            "Flash Scene Mode is only available when Clip Type is set to 'flash' "
            "in the Edit & Commit tab."
        )
    else:
        st.markdown("### Flash Scene Mode – Flash Scene Generator (AI)")
        st.caption(
            "Design a full flash mini-scene (A1, A2, A3, F1, F1R, F2, F2R, S, X). "
            "Then load individual roles into the clip editor below. Flash introduces "
            "new CEFR items."
        )

        flash_title = st.text_input(
            "Flash scene title",
            value=st.session_state.get("flash_scene_title", ""),
            key="flash_scene_title",
            help=(
                "High-level name for this flash scene "
                "(e.g., 'Dodge the Falling Lanterns')."
            ),
        )

        flash_cefr = st.selectbox(
            "Flash scene CEFR level",
            options=["A1", "A2", "B1", "B2", "C1", "C2"],
            index=["A1", "A2", "B1", "B2", "C1", "C2"].index(cefr_level),
            key="flash_scene_cefr",
            help="Overall CEFR level for this flash sequence.",
        )

        flash_targets_raw = st.text_area(
            "Flash scene target phrases (comma separated)",
            value=st.session_state.get("flash_scene_targets_raw", ""),
            key="flash_scene_targets_raw",
            height=60,
            help=(
                "Words/phrases you want this flash scene to teach. These should "
                "live in the learning language."
            ),
        )

        flash_style_notes = st.text_area(
            "Flash scene setting / style notes",
            value=st.session_state.get("flash_scene_style_notes", ""),
            key="flash_scene_style_notes",
            height=80,
            help="Describe the setting, characters, and vibe for the flash scene.",
        )

        flash_gen_mode = st.radio(
            "Generation mode",
            ["Text-only", "Image + CEFR (simple)"],
            index=0,
            key="flash_scene_gen_mode",
            help=(
                "Image mode lets you attach a picture conceptually; we still "
                "generate text-only prompts for now."
            ),
        )

        uploaded_image = None
        image_desc = ""
        if flash_gen_mode == "Image + CEFR (simple)":
            uploaded_image = st.file_uploader(
                "Scene image (optional)",
                type=["png", "jpg", "jpeg"],
                key="flash_scene_image",
            )
            image_desc = st.text_area(
                "Image description (what is in the picture?)",
                value=st.session_state.get("flash_scene_image_desc", ""),
                key="flash_scene_image_desc",
                height=80,
                help=(
                    "Describe the key elements of the image so AI can weave them "
                    "into the story."
                ),
            )

        if st.button("✨ Generate Flash Scene (AI)"):
            if not OPENAI_API_KEY or not openai_client:
                st.error("OPENAI_API_KEY is not set or OpenAI client is unavailable.")
            else:
                try:
                    target_phrases_list = [
                        p.strip()
                        for p in flash_targets_raw.split(",")
                        if p.strip()
                    ]

                    mode_desc = "text-only"
                    if flash_gen_mode.startswith("Image"):
                        mode_desc = "image_plus_cefr"

                    image_hint = ""
                    if image_desc.strip():
                        image_hint = (
                            "The flash scene should be inspired by this image "
                            f"description: {image_desc.strip()}"
                        )

                    system_msg = (
                        "You are designing a branching 'flash' mini-scene for a "
                        "language-learning game. The scene consists of fixed roles: "
                        "A1, A2, A3, F1, F1R, F2, F2R, S, X. Flash scenes introduce "
                        "new CEFR-aligned vocabulary. The learning language is "
                        f"{learning_language}. You MUST return valid JSON only, "
                        "no extra commentary."
                    )

                    user_msg = f"""
Design a flash scene with CEFR level {flash_cefr} and the following target phrases: {target_phrases_list}.

Scene title: {flash_title}
Global style/setting notes: {flash_style_notes}
Learning language: {learning_language}.
Generation mode: {mode_desc}.
{image_hint}

Define the scene as JSON with this structure:

{{
  "scene_title": "...",
  "cefr_level": "A1|A2|B1|B2|C1|C2",
  "global_story": "One-paragraph description of the whole flash mini-story.",
  "target_phrases": ["..."],
  "clips": [
    {{
      "role": "A1|A2|A3|S|F1|F1R|F2|F2R|X",
      "title": "Short title",
      "summary": "What happens visually in this role.",
      "suggested_duration_sec": 4,
      "visual_prompt": "A detailed visual prompt suitable for a text-to-video or text-to-image model.",
      "target_phrases": ["..."]
    }}
  ]
}}

Rules:
- Include ALL roles: A1, A2, A3, F1, F1R, F2, F2R, S, X (each exactly once).
- Make sure target phrases appear naturally across the scene.
- Keep suggested_duration_sec between 3 and 10.
- Keep vocabulary roughly within or just above CEFR {flash_cefr} (loose mode, not strict).
"""

                    with st.spinner("Calling OpenAI to generate flash scene..."):
                        completion = openai_client.chat.completions.create(
                            model="gpt-4.1-mini",
                            response_format={"type": "json_object"},
                            messages=[
                                {"role": "system", "content": system_msg},
                                {"role": "user", "content": user_msg},
                            ],
                        )

                    content = completion.choices[0].message.content
                    try:
                        scene = json.loads(content)
                    except Exception:
                        scene = {"raw": content}

                    st.session_state["flash_scene_ai"] = scene
                    st.success("Flash scene generated.")

                except Exception as e:
                    st.error(f"Error generating flash scene: {e}")

        if st.session_state.get("flash_scene_ai"):
            st.markdown("#### Flash Scene Structure (AI)")
            scene = st.session_state["flash_scene_ai"]
            st.json(scene)

            clips = scene.get("clips", []) if isinstance(scene, dict) else []
            if clips:
                def _label(i: int) -> str:
                    c = clips[i]
                    role = c.get("role", f"clip_{i+1}")
                    title = c.get("title", "")
                    return f"{role}: {title}" if title else role

                selected_idx = st.selectbox(
                    "Choose flash role to load into clip editor",
                    options=list(range(len(clips))),
                    format_func=_label,
                    key="flash_scene_clip_choice",
                )

                if st.button("⬇️ Load selected flash role into builder"):
                    chosen = clips[selected_idx]

                    summary = (
                        chosen.get("visual_prompt")
                        or chosen.get("summary")
                        or ""
                    )
                    st.session_state["story_text"] = summary.strip() or (
                        st.session_state.get("story_text", "")
                    )

                    tps = (
                        chosen.get("target_phrases")
                        or scene.get("target_phrases")
                        or []
                    )
                    if isinstance(tps, list):
                        st.session_state["target_phrases_raw"] = ", ".join(tps)

                    dur = chosen.get("suggested_duration_sec")
                    if isinstance(dur, (int, float)):
                        dur_int = max(2, min(20, int(dur)))
                        st.session_state["duration_sec"] = dur_int

                    role = chosen.get("role")
                    if role:
                        st.session_state["flash_role"] = role

                    st.success(
                        f"Loaded flash role {role or selected_idx+1} into "
                        "the builder."
                    )


# ============================
# Edit & Commit Mode
# ============================
with commit_tab:
    st.markdown("### Edit & Commit")
    st.caption(
        "This is the final clip editor. Writer Mode and Flash Scene Mode can prefill "
        "fields, but here you name the clip, set its type/CEFR/learning-language, "
        "choose an engine, and then commit it to JSON / RunPod."
    )

    current_id = st.session_state.get("clip_id", "").strip()
    suggested_id = current_id

    if not suggested_id:
        scene_title = st.session_state.get("flash_scene_title") or "clip"
        role = st.session_state.get("flash_role") or ""
        base_slug = re.sub(r"[^a-z0-9]+", "_", scene_title.lower()).strip("_")
        if role:
            suggested_id = f"{base_slug}_{role}"
        else:
            suggested_id = base_slug or "untitled_clip"

    col_meta1, col_meta2, col_meta3 = st.columns(3)

    with col_meta1:
        st.text_input(
            "Clip ID (file name, no spaces)",
            value=suggested_id,
            key="clip_id",
            help=(
                "Name this specific clip. Auto-suggested from flash scene title/role "
                "when available."
            ),
        )

    with col_meta2:
        st.selectbox(
            "Clip Type",
            options=["flash", "hero", "guild", "regenerate"],
            index=["flash", "hero", "guild", "regenerate"].index(
                st.session_state.get("clip_type", clip_type)
            ),
            key="clip_type",
        )
        st.selectbox(
            "CEFR Level",
            options=["A1", "A2", "B1", "B2", "C1", "C2"],
            index=["A1", "A2", "B1", "B2", "C1", "C2"].index(
                st.session_state.get("cefr_level", cefr_level)
            ),
            key="cefr_level",
        )

    with col_meta3:
        st.selectbox(
            "Learning Language (target language)",
            options=[("English", "en"), ("Japanese", "ja")],
            index=[("English", "en"), ("Japanese", "ja")].index(
                ("English", "en")
                if st.session_state.get("learning_language", "en") == "en"
                else ("Japanese", "ja")
            ),
            format_func=lambda x: x[0],
            key="learning_language_select",
        )
        # keep a simple string in session_state for easier use
        st.session_state["learning_language"] = st.session_state[
            "learning_language_select"
        ][1]

    # Engine selection
    st.markdown("### Engine & Workflow")

    engine_keys = list(ENGINE_REGISTRY.keys())
    current_engine_key = st.session_state.get("engine_key", DEFAULT_ENGINE_KEY)
    if current_engine_key not in engine_keys:
        current_engine_key = DEFAULT_ENGINE_KEY

    engine_index = engine_keys.index(current_engine_key)

    selected_engine_key = st.selectbox(
        "Render engine",
        options=engine_keys,
        index=engine_index,
        format_func=lambda k: ENGINE_REGISTRY[k]["label"],
        key="engine_key_select",
    )

    st.session_state["engine_key"] = selected_engine_key
    engine_cfg = ENGINE_REGISTRY[selected_engine_key]

    st.caption(
        f"**Mode:** {engine_cfg['mode']} • "
        f"**Workflow:** {engine_cfg['workflow_template']} • "
        f"**Notes:** {engine_cfg['notes']}"
    )

    if selected_engine_key != "wan25_api_t2v":
        st.info(
            "Right now, actual rendering still uses WAN 2.5 API under the hood. "
            "This selector is for routing / metadata and for Yue's Comfy workflows."
        )

    # Refresh convenience vars
    clip_type = st.session_state["clip_type"]
    cefr_level = st.session_state["cefr_level"]
    learning_language = st.session_state["learning_language"]
    engine_key = st.session_state["engine_key"]

    st.markdown("---")
    st.caption(
        "Scroll down to edit the Story / Prompt, Visual & Technical settings, "
        "Audio & Speech, Director style, and Branching. When you're ready, use "
        "the JSON preview and actions to save or render."
    )

# ------------------------------------------------------------
# Main clip editor sections (shared by all modes)
# ------------------------------------------------------------

col_left, col_right = st.columns([2, 1])

# ============================
# 2. Story / Prompt
# ============================
with col_left:
    st.markdown("### 2. Story / Prompt (final clip prompt)")

    story_text = st.text_area(
        "Story or Prompt (what happens in this clip)",
        value=st.session_state.get("story_text", ""),
        key="story_text",
        height=120,
    )

    target_phrases_raw = st.text_area(
        "Target Phrases (comma separated, in learning language)",
        value=st.session_state.get("target_phrases_raw", ""),
        key="target_phrases_raw",
        height=60,
        help=(
            "Phrases to be assessed or practiced in this scene, in the learning "
            "language."
        ),
    )

    target_phrases = [p.strip() for p in target_phrases_raw.split(",") if p.strip()]

    # CEFR checks (loose mode: warn, don't block)
    if learning_language:
        cefr_data = load_cefr_for_language(learning_language)
        if not cefr_data.get("items"):
            st.warning(
                f"No CEFR data found for language '{learning_language}'. "
                "You can add a JSON file in /opt/timetrek/cefr to enable CEFR checks."
            )
            cefr_check_results = []
        else:
            cefr_check_results = cefr_checks_for_phrases(
                learning_language,
                cefr_level,
                target_phrases,
            )

        if cefr_check_results:
            st.markdown("**CEFR alignment (loose mode – warnings only):**")
            for check in cefr_check_results:
                phrase = check["phrase"]
                status = check["status"]
                msg = check["message"]
                topics = check.get("topics") or []
                topic_str = f" (topics: {', '.join(topics)})" if topics else ""
                if status == "in_range":
                    st.markdown(f"- ✅ **{phrase}** – {msg}{topic_str}")
                elif status == "above_level":
                    st.markdown(f"- ⚠️ **{phrase}** – {msg}{topic_str}")
                elif status == "unknown":
                    st.markdown(f"- ❓ **{phrase}** – {msg}")
                else:
                    st.markdown(f"- ℹ️ **{phrase}** – {msg}")

# ============================
# 3. Visual & Technical
# ============================
with col_left:
    st.markdown("### 3. Visual & Technical Settings")

    col_res, col_fps, col_dur = st.columns([2, 1, 1])

    with col_res:
        resolution_label = st.selectbox(
            "Resolution",
            options=[
                "1280 x 720 (16:9)",
                "720 x 1280 (vertical)",
                "512 x 512 (square)",
            ],
            index=0,
        )

    with col_fps:
        fps = st.selectbox("FPS", options=[12, 16, 24, 30], index=1)

    with col_dur:
        duration_sec = st.slider(
            "Duration (seconds)",
            min_value=2,
            max_value=20,
            value=st.session_state.get("duration_sec", 6),
            step=1,
            key="duration_sec",
        )

    try:
        base_res = resolution_label.split("(")[0].strip()
        width_str, height_str = [x.strip() for x in base_res.split("x")]
        width = int(width_str)
        height = int(height_str)
    except Exception:
        width, height = 1280, 720

# ============================
# 4. Audio & Speech
# ============================
with col_right:
    st.markdown("### 4. Audio & Speech")

    has_spoken_audio = st.checkbox(
        "This clip will have spoken audio (voice acting / narration)",
        value=False,
    )
    require_lip_sync = st.checkbox(
        "Require lip sync in video (only if we will inject audio)",
        value=False,
    )

    no_speech_prompt_hint = st.text_input(
        "Negative Prompt Hint for Speech",
        value=(
            "no subtitles, no on-screen text, no visible mouth movement for speech"
        ),
        help=(
            "Used to discourage characters from talking when we want silent "
            "reaction."
        ),
    )

# ============================
# 5. Director's Bible
# ============================
with col_right:
    st.markdown("### 5. Director's Bible")

    selected_director = st.selectbox(
        "Director Style",
        options=director_names,
        index=0,
    )

    current_profile = director_presets.get(selected_director, {})

    st.markdown("**Base Profile (from preset):**")
    st.write(current_profile)

    st.markdown("**Override for this clip (optional):**")
    override_camera = st.text_area(
        "Camera Movement Override",
        value="",
        height=60,
        placeholder="Leave blank to use preset camera movement.",
    )
    override_lighting = st.text_area(
        "Lighting Override",
        value="",
        height=60,
        placeholder="Leave blank to use preset lighting style.",
    )
    override_mood = st.text_area(
        "Mood / Energy Override",
        value="",
        height=60,
        placeholder="Leave blank to use preset mood.",
    )
    override_extra = st.text_area(
        "Extra Styling Notes",
        value="",
        height=60,
        placeholder=(
            "E.g., 'slight film grain, anamorphic bokeh, subtle fog in distance'"
        ),
    )

    st.markdown("---")
    st.markdown("**Save as New Director Preset**")
    new_director_name = st.text_input(
        "New Director Name",
        value="",
        placeholder="e.g. Neil Metzger's Fantasy Style",
    )
    if st.button("Save New Director Preset"):
        if new_director_name.strip():
            new_profile = current_profile.copy()
            if override_camera.strip():
                new_profile["camera_movement"] = override_camera.strip()
            if override_lighting.strip():
                new_profile["lighting_style"] = override_lighting.strip()
            if override_mood.strip():
                new_profile["mood"] = override_mood.strip()
            if override_extra.strip():
                new_profile["extra"] = override_extra.strip()
            save_director_preset(new_director_name.strip(), new_profile)
            st.success(f"Saved new director preset: {new_director_name.strip()}")
        else:
            st.error("Please enter a name for the new director preset.")

# ============================
# 6. Branching / Navigation
# ============================

with col_left:
    if st.session_state.get("clip_type", "flash") != "flash":
        st.markdown("### 6. Branching / Navigation (optional)")
        next_clip_id = st.text_input(
            "Next clip ID (linear progression, optional)",
            value=st.session_state.get("branch_next", ""),
            key="branch_next",
            help=(
                "For hero/guild clips: where should the story go after this clip?"
            ),
        )
        on_success_clip_id = None
        on_fail_clip_id = None
    else:
        st.markdown("### 6. Branching / Navigation (flash auto-flow)")
        st.info(
            "Flash branching is generated automatically from the flash role and "
            "clip ID.\n\n"
            "Flow pattern:\n"
            "• Best path: A1 → A2 → A3 → S → Next Scene\n"
            "• One fail: A1 → A2 → A3 → F1 → F1R → S → Next Scene\n"
            "• Two fails + success: A1 → A2 → A3 → F1 → F1R → F2 → F2R → S → "
            "Next Scene\n"
            "• Scene fail: A1 → A2 → A3 → F1 → F1R → F2 → F2R → X (Scene Fail)\n\n"
            "No manual branching fields needed here; IDs are auto-derived like "
            "scene_slug_ROLE (e.g., flash_kyoto_intro_A2, flash_kyoto_intro_S)."
        )
        next_clip_id = None
        on_success_clip_id = None
        on_fail_clip_id = None

# Flash-specific storyboard role / flow selector
if st.session_state.get("clip_type", "flash") == "flash":
    st.markdown("### 6b. Flash Scene Role & Flow")

    flash_role = st.selectbox(
        "Role within flash scene",
        ["A1", "A2", "A3", "S", "F1", "F1R", "F2", "F2R", "X"],
        index=["A1", "A2", "A3", "S", "F1", "F1R", "F2", "F2R", "X"].index(
            st.session_state.get("flash_role", "A1")
        ),
        key="flash_role",
        help=(
            "Choose which part of the flash sequence this clip represents:\n"
            "A1/A2/A3 = main action beats, F1/F1R/F2/F2R = failures + retries, "
            "S = success, X = scene fail."
        ),
    )

    st.info(
        "Flash flow overview:\n"
        "• Best path: A1 → A2 → A3 → S → Next Scene\n"
        "• One fail: A1 → A2 → A3 → F1 → F1R → S → Next Scene\n"
        "• Two fails + success: A1 → A2 → A3 → F1 → F1R → F2 → F2R → S → "
        "Next Scene\n"
        "• Scene fail: A1 → A2 → A3 → F1 → F1R → F2 → F2R → X (Scene Fail)"
    )

# ------------------------------------------------------------
# Build clip JSON in memory
# ------------------------------------------------------------

director_profile = director_presets.get(selected_director, {}).copy()
if override_camera.strip():
    director_profile["camera_movement"] = override_camera.strip()
if override_lighting.strip():
    director_profile["lighting_style"] = override_lighting.strip()
if override_mood.strip():
    director_profile["mood"] = override_mood.strip()
if override_extra.strip():
    director_profile["extra"] = override_extra.strip()

final_clip_id = st.session_state.get("clip_id", clip_id)
final_clip_type = st.session_state.get("clip_type", clip_type)
final_cefr_level = st.session_state.get("cefr_level", cefr_level)
final_flash_role = (
    st.session_state.get("flash_role") if final_clip_type == "flash" else None
)
final_learning_language = st.session_state.get(
    "learning_language", learning_language
)
final_engine_key = st.session_state.get("engine_key", DEFAULT_ENGINE_KEY)
final_engine_cfg = ENGINE_REGISTRY.get(final_engine_key, ENGINE_REGISTRY[DEFAULT_ENGINE_KEY])

# Branching logic
branching = {
    "next": None,
    "on_success": None,
    "on_fail": None,
}

if final_clip_type != "flash":
    branching["next"] = next_clip_id or None
else:
    role = final_flash_role or ""
    scene_slug = final_clip_id
    if role:
        suffix = "_" + role
        if final_clip_id.endswith(suffix):
            scene_slug = final_clip_id[: -len(suffix)]

    def role_to_id(r: str | None) -> str | None:
        if not r:
            return None
        return f"{scene_slug}_{r}"

    if role == "A1":
        branching["next"] = role_to_id("A2")
    elif role == "A2":
        branching["next"] = role_to_id("A3")
    elif role == "A3":
        branching["on_success"] = role_to_id("S")
        branching["on_fail"] = role_to_id("F1")
    elif role == "F1":
        branching["next"] = role_to_id("F1R")
    elif role == "F1R":
        branching["on_success"] = role_to_id("S")
        branching["on_fail"] = role_to_id("F2")
    elif role == "F2":
        branching["next"] = role_to_id("F2R")
    elif role == "F2R":
        branching["on_success"] = role_to_id("S")
        branching["on_fail"] = role_to_id("X")
    elif role in ("S", "X"):
        branching["next"] = None

# Resolve CEFR items metadata for this clip
cefr_items_for_clip = resolve_cefr_items_for_phrases(
    final_learning_language,
    target_phrases,
)

clip = {
    "clip_id": final_clip_id,
    "clip_type": final_clip_type,
    "learning_language": final_learning_language,
    "cefr_level": final_cefr_level,
    "story": story_text,
    "target_phrases": target_phrases,
    "cefr_items": cefr_items_for_clip,
    "technical": {
        "width": width,
        "height": height,
        "frame_rate": fps,
        "duration_sec": st.session_state.get("duration_sec", duration_sec),
    },
    "director": {
        "name": selected_director,
        "profile": director_profile,
    },
    "audio": {
        "has_spoken_audio": has_spoken_audio,
        "require_lip_sync": require_lip_sync,
        "no_speech_prompt_hint": no_speech_prompt_hint,
    },
    "branching": branching,
    "flash_role": final_flash_role,
    "render": {
        "engine_key": final_engine_key,
        "workflow_template": final_engine_cfg["workflow_template"],
        "expected_output": f"{final_clip_id}{final_engine_cfg['expected_output_ext']}",
    },
}

render_instructions = {
    "engine_key": final_engine_key,
    "engine_label": final_engine_cfg["label"],
    "mode": final_engine_cfg["mode"],
    "comfy_workflow_template": final_engine_cfg["workflow_template"],
    "clip_id": clip["clip_id"],
    "expected_output": f"{clip['clip_id']}{final_engine_cfg['expected_output_ext']}",
    "notes": final_engine_cfg["notes"],
}

# ------------------------------------------------------------
# UI: Preview + actions
# ------------------------------------------------------------

st.markdown("### 7. Clip JSON Preview")
st.json(clip)

st.markdown("### 8. Render Instructions (for ComfyUI)")
st.code(json.dumps(render_instructions, ensure_ascii=False, indent=2), language="json")

st.markdown("### 9. Actions")

col_save, col_runpod = st.columns(2)

with col_save:
    if st.button("💾 Save Clip JSON"):
        cid = clip["clip_id"]
        if not cid.strip():
            st.error("Clip ID is required to save.")
        else:
            out_path = CLIPS_DIR / f"{cid}.json"
            try:
                with out_path.open("w", encoding="utf-8") as f:
                    json.dump(clip, f, ensure_ascii=False, indent=2)

                # Mark CEFR items as taught (loose, content-author centric)
                mark_cefr_items_taught(final_learning_language, target_phrases)

                st.success(
                    f"Saved clip to {out_path} and updated CEFR taught flags where "
                    "applicable."
                )
            except Exception as e:
                st.error(f"Error saving clip JSON: {e}")

with col_runpod:
    if st.button("🚀 Send to RunPod / ComfyUI"):
        cid = clip["clip_id"]
        if not cid.strip():
            st.error("Clip ID is required before sending.")
        else:
            try:
                comfy_prompt = build_comfy_prompt_from_clip(
                    clip, engine_key=final_engine_key
                )
                payload = {"prompt": comfy_prompt}

                st.write("Sending prompt to Render API...")
                resp = requests.post(
                    f"{RUNPOD_API_URL}/render",
                    json=payload,
                    timeout=60,
                )

                # Try to parse JSON, but fall back to raw text if needed
                try:
                    data = resp.json()
                except Exception:
                    data = None

                if resp.status_code != 200:
                    # Surface the error body so we can see Comfy's complaint
                    st.error(
                        f"Worker /render returned {resp.status_code}: {resp.text}"
                    )
                    if data is not None:
                        st.json(data)
                else:
                    status = data.get("status")
                    prompt_id = data.get("prompt_id")

                    if status != "queued" or not prompt_id:
                        st.error(
                            f"Unexpected response from worker: {data}"
                        )
                    else:
                        # Save latest render job info in session state
                        st.session_state["last_prompt_id"] = prompt_id
                        st.session_state["last_render_status"] = status
                        st.session_state["last_render_filename"] = None

                        st.success(
                            f"Render job queued on RunPod. Prompt ID: {prompt_id}"
                        )
                        st.info(
                            "The worker will render this clip asynchronously. "
                            "The status panel below will check progress via "
                            f"/result/{prompt_id}."
                        )
                        st.json(data)
            except Exception as e:
                st.error(f"Error sending to RunPod: {e}")

# ------------------------------------------------------------
# Render Status Panel (polls worker /result if we have a prompt_id)
# ------------------------------------------------------------

st.markdown("### 10. Render Status")

last_prompt_id = st.session_state.get("last_prompt_id")
last_status = st.session_state.get("last_render_status")
last_filename = st.session_state.get("last_render_filename")

if not last_prompt_id:
    st.info("No render job has been queued in this session yet.")
else:
    st.write(f"Last Prompt ID: `{last_prompt_id}`")

    # Button to re-check status from the worker
    if st.button("🔄 Refresh Render Status"):
        try:
            result_resp = requests.get(
                f"{RUNPOD_API_URL}/result/{last_prompt_id}",
                timeout=30,
            )
            result_resp.raise_for_status()
            result_data = result_resp.json()

            status = result_data.get("status")
            filename = result_data.get("filename")

            st.session_state["last_render_status"] = status
            st.session_state["last_render_filename"] = filename

            if status == "running":
                st.info("Render is still running on RunPod / ComfyUI.")
            elif status == "success":
                if filename:
                    st.success(
                        f"Render completed successfully. Output filename: {filename}"
                    )
                else:
                    st.success(
                        "Render completed successfully, but no filename was "
                        "returned by the worker."
                    )
            elif status == "failed":
                st.error("Render failed. Check the worker / Comfy logs for details.")
            elif status == "not_found":
                st.warning(
                    "Worker reports this prompt_id was not found in history. "
                    "It may have expired or the worker was restarted."
                )
            else:
                st.warning(f"Unknown status from worker: {status}")

            st.json(result_data)

        except Exception as e:
            st.error(f"Error checking render status: {e}")

    # Show last known status without hitting the API
    if last_status:
        st.caption(
            f"Last known status: {last_status}"
            + (f" • filename: {last_filename}" if last_filename else "")
        )
