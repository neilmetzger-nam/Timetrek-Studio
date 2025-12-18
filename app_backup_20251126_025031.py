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
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

DIRECTOR_PRESETS_PATH = BASE_DIR / "director_presets" / "directors_bible.json"
CEFR_DIR = BASE_DIR / "cefr"

WAN25_API_BASE_URL = os.environ.get("WAN25_API_BASE_URL")
WAN25_API_KEY = os.environ.get("WAN25_API_KEY")

WAN25_HEADERS = {
    "Authorization": f"Bearer {WAN25_API_KEY}" if WAN25_API_KEY else "",
    "Content-Type": "application/json",
}

WAN25_MODEL = "wan-2.5-t2v"

# Engines / workflows that this tool knows about.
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
            "Local HunyuanVideo 1.5 Image-to-Video on RunPod, via ComfyUI HYITV template. "
            "This uses a starting still image plus prompt & technical metadata from the clip JSON."
        ),
        "expected_output_ext": ".mp4",
    },
    "wan25_api_t2v_debug": {
        "label": "WAN 2.5 API (debug variant)",
        "mode": "video",
        "workflow_template": "Wan_TT_Base_Debug",
        "notes": "Debugging variant for WAN 2.5 but same basic API behavior.",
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


def load_director_presets() -> Dict[str, dict]:
    if not DIRECTOR_PRESETS_PATH.is_file():
        return {}
    try:
        with DIRECTOR_PRESETS_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return data


DIRECTOR_PRESETS = load_director_presets()


def load_cefr_for_language(lang: str) -> dict:
    """Load CEFR items for a given language code, e.g. 'en', 'ja'."""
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
    phrase_set = {p.strip().casefold() for p in phrases if p.strip()}
    changed = False
    for item in items:
        text = item.get("text", "")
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
    phrase_set = {p.strip().casefold() for p in phrases if p.strip()}
    results = []
    for item in items:
        txt = item.get("text", "")
        if not txt:
            continue
        if txt.casefold() in phrase_set:
            results.append(item)
    return results


def cefr_level_sort_key(level: str) -> int:
    return CEFR_LEVEL_ORDER.get(level, 999)


# ------------------------------------------------------------
# Helper: WAN 2.5 API wrapper (AI breakdown)
# ------------------------------------------------------------

def wan25_analyze_story(story: str, level: str, language: str) -> dict:
    """Use WAN 2.5 (via WanTextToVideoApi) to propose shot breakdown, etc."""
    if not WAN25_API_BASE_URL or not WAN25_API_KEY:
        return {
            "error": "WAN 2.5 API is not configured. Set WAN25_API_BASE_URL and WAN25_API_KEY."
        }

    prompt = (
        f"You are a cinematic director helping design game-ready shots for TimeTrek.\n\n"
        f"Story snippet:\n{story}\n\n"
        f"Target CEFR level: {level}\n"
        f"Target learning language: {language}\n\n"
        f"Return JSON with:\n"
        f"- 'shots': list of 2-5 shot objects. Each shot has 'description', 'camera', 'duration_sec'.\n"
        f"- 'visual_motifs': list of strings.\n"
        f"- 'language_notes': short notes on how to keep the language at the given CEFR level.\n"
    )

    payload = {
        "model": WAN25_MODEL,
        "input": prompt,
        "parameters": {
            "response_format": {"type": "json_object"},
            "max_output_tokens": 1024,
        },
    }

    try:
        resp = requests.post(
            WAN25_API_BASE_URL.rstrip("/") + "/v1/generate",
            headers=WAN25_HEADERS,
            json=payload,
            timeout=60,
        )
    except Exception as e:
        return {"error": f"Request error: {e}"}

    if resp.status_code != 200:
        try:
            err = resp.json()
        except Exception:
            err = resp.text
        return {"error": f"HTTP {resp.status_code}: {err}"}

    try:
        data = resp.json()
    except Exception as e:
        return {"error": f"Bad JSON from WAN 2.5: {e}"}

    # The WanTextToVideoApi response structure for json_object will have the content
    # in something like data["output"]["choices"][0]["message"]["content"]
    try:
        message = (
            data["output"]["choices"][0]["message"]["content"]
        )
        # message is expected to be a JSON string
        parsed = json.loads(message)
        return parsed
    except Exception:
        return {"error": f"Unexpected WAN 2.5 response: {data}"}


# ------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="TimeTrek Clip Builder",
        layout="wide",
    )

    st.title("🎬 TimeTrek Scripting Tool (Clip Builder)")

    tab_writer, tab_flash_flow, tab_edit_commit = st.tabs(
        ["Writer Mode", "Flash Scene Planner", "Edit & Commit"]
    )

    # ========================================================
    # TAB 1: Writer Mode
    # ========================================================
    with tab_writer:
        render_writer_mode()

    # ========================================================
    # TAB 2: Flash Scene Planner
    # ========================================================
    with tab_flash_flow:
        render_flash_scene_planner()

    # ========================================================
    # TAB 3: Edit & Commit
    # ========================================================
    with tab_edit_commit:
        render_edit_and_commit()


# ------------------------------------------------------------
# Writer Mode
# ------------------------------------------------------------

def render_writer_mode():
    st.header("Writer Mode: Define a Clip")

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("### 1. Basic Clip Metadata")

        clip_id = st.text_input(
            "Clip ID",
            value=st.session_state.get("clip_id", ""),
            help="Unique identifier, e.g. flash_echo_intro_01_KyotoTori",
        )
        st.session_state["clip_id"] = clip_id

        clip_type = st.selectbox(
            "Clip Type",
            options=["single", "flash", "branch"],
            index=["single", "flash", "branch"].index(
                st.session_state.get("clip_type", "flash")
            ),
        )
        st.session_state["clip_type"] = clip_type

        flash_role = None
        if clip_type == "flash":
            flash_role = st.selectbox(
                "Flash Role",
                options=["A1", "A2", "A3", "F1", "F1R", "F2", "F2R", "S", "X"],
                index=0,
                help="A1/A2/A3 = ascending; F1/F2 = fail; F1R/F2R = redemption; S = success; X = hard fail.",
            )
            st.session_state["flash_role"] = flash_role
        else:
            st.session_state["flash_role"] = None

        next_clip_id = st.text_input(
            "Next Clip ID (non-flash fallback)",
            value=st.session_state.get("next_clip_id", ""),
            help=(
                "For non-flash clips, this is the next clip in sequence. "
                "For flash clips, branching rules often override this."
            ),
        )
        st.session_state["next_clip_id"] = next_clip_id

    with col_right:
        st.markdown("### 2. Learning & Engine")

        learning_language = st.selectbox(
            "Learning Language",
            options=["en", "es", "fr", "de", "ja", "ko", "zh"],
            index=["en", "es", "fr", "de", "ja", "ko", "zh"].index(
                st.session_state.get("learning_language", "en")
            ),
        )
        st.session_state["learning_language"] = learning_language

        cefr_level = st.selectbox(
            "Primary CEFR Level",
            options=["A1", "A2", "B1", "B2", "C1"],
            index=["A1", "A2", "B1", "B2", "C1"].index(
                st.session_state.get("cefr_level", "A1")
            ),
        )
        st.session_state["cefr_level"] = cefr_level

        engine_key = st.selectbox(
            "Render Engine",
            options=list(ENGINE_REGISTRY.keys()),
            index=list(ENGINE_REGISTRY.keys()).index(
                st.session_state.get("engine_key", DEFAULT_ENGINE_KEY)
            ),
            format_func=lambda k: ENGINE_REGISTRY[k]["label"],
        )
        st.session_state["engine_key"] = engine_key

        engine_cfg = ENGINE_REGISTRY[engine_key]
        st.caption(
            f"**Mode:** {engine_cfg['mode']} · "
            f"**Template:** {engine_cfg['workflow_template']} · "
            f"**Notes:** {engine_cfg['notes']}"
        )

    st.markdown("### 3. Story & Target Phrases")

    col_story, col_targets = st.columns([2, 1])

    with col_story:
        story_text = st.text_area(
            "Story / Shot Description",
            value=st.session_state.get("story", ""),
            height=200,
            help=(
                "Describe what happens visually in this clip. "
                "This becomes the prompt basis for video engines (WAN, Hunyuan, etc.)."
            ),
        )
        st.session_state["story"] = story_text

    with col_targets:
        targets_raw = st.text_area(
            "Target Phrases (comma-separated)",
            value=st.session_state.get("target_phrases_raw", "Hello, my name is Echo."),
            help="Used for CEFR alignment and teaching goals.",
        )
        st.session_state["target_phrases_raw"] = targets_raw
        target_phrases = [t.strip() for t in targets_raw.split(",") if t.strip()]
        st.markdown("**Parsed target phrases:**")
        if target_phrases:
            for p in target_phrases:
                st.write(f"- {p}")
        else:
            st.write("_None yet_.")

    st.markdown("### 3.5 AI Assist (WAN 2.5)")

    col_ai_left, col_ai_right = st.columns([2, 1])

    with col_ai_left:
        st.markdown("#### AI Shot Breakdown (Optional)")
        if st.button("Ask WAN 2.5 for shot breakdown"):
            with st.spinner("Calling WAN 2.5..."):
                result = wan25_analyze_story(
                    story_text,
                    cefr_level,
                    learning_language,
                )
            if "error" in result:
                st.error(result["error"])
            else:
                st.session_state["ai_breakdown"] = result
                st.success("WAN 2.5 breakdown received.")

        if "ai_breakdown" in st.session_state:
            st.markdown("**AI Breakdown (raw JSON):**")
            st.json(st.session_state["ai_breakdown"])

    with col_ai_right:
        st.markdown("#### CEFR Alignment")
        cefr_data = load_cefr_for_language(learning_language)
        items = cefr_data.get("items", [])
        if not items:
            st.info("No CEFR data found for this language.")
        else:
            st.markdown("We will try to match target phrases against CEFR items:")
            cefr_items_for_clip = resolve_cefr_items_for_phrases(
                learning_language, target_phrases
            )
            if cefr_items_for_clip:
                cefr_items_for_clip_sorted = sorted(
                    cefr_items_for_clip,
                    key=lambda x: cefr_level_sort_key(x.get("level", "A1")),
                )
                for item in cefr_items_for_clip_sorted:
                    phrase = item.get("text", "")
                    level = item.get("level", "A1")
                    topic = item.get("topic", "")
                    st.markdown(
                        f"- **{phrase}** — CEFR {level}"
                        + (f" (topic: {topic})" if topic else "")
                    )
            else:
                st.write("_No matches found in CEFR dataset for these phrases._")

    st.markdown("### 3. Visual & Technical Settings")

    col_vis_left, col_vis_right = st.columns([2, 1])

    with col_vis_left:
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
            st.session_state["resolution_label"] = resolution_label

        with col_fps:
            fps = st.selectbox(
                "FPS",
                options=[12, 16, 24, 30],
                index=[12, 16, 24, 30].index(
                    st.session_state.get("fps", 16)
                ),
            )
            st.session_state["fps"] = fps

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

        # Optional: starting image for image→video engines like Hunyuan I2V
        st.markdown("#### Start Image (for image→video engines)")
        st.caption(
            "If you are using an image→video engine (e.g. Hunyuan 1.5 I2V), this "
            "will be used as the starting frame. For now this is just a filename "
            "that your ComfyUI workflow can load from its /input folder."
        )
        st.text_input(
            "Start image filename (optional)",
            value=st.session_state.get("start_image_filename", ""),
            key="start_image_filename",
            help="Example: Guild Scene 01.png or kyoto_torii_01.png",
        )

    with col_vis_right:
        st.markdown("### 4. Audio & Speech")

        has_spoken_audio = st.checkbox(
            "This clip will have spoken audio (voice acting / narration)",
            value=st.session_state.get("has_spoken_audio", False),
        )
        st.session_state["has_spoken_audio"] = has_spoken_audio

        require_lip_sync = st.checkbox(
            "Require lip sync in video (only if we will inject audio later)",
            value=st.session_state.get("require_lip_sync", False),
        )
        st.session_state["require_lip_sync"] = require_lip_sync

        no_speech_prompt_hint = st.text_input(
            "Negative Prompt Hint for No-Speech Clips",
            value=st.session_state.get(
                "no_speech_prompt_hint",
                "no subtitles, no on-screen text, no visible mouth movement for speech",
            ),
            help=(
                "Used as a negative prompt when we do NOT plan to have speech in the video. "
                "For clips with voice acting, engines may ignore this."
            ),
        )
        st.session_state["no_speech_prompt_hint"] = no_speech_prompt_hint

    st.markdown("### 5. Director & Mood")

    col_dir_left, col_dir_right = st.columns([1, 1])

    with col_dir_left:
        director_name = st.selectbox(
            "Director Preset",
            options=["(None)"] + sorted(DIRECTOR_PRESETS.keys()),
            index=sorted(DIRECTOR_PRESETS.keys()).index(
                st.session_state.get("director_name", "Studio Default")
            )
            + 1
            if st.session_state.get("director_name", "Studio Default") in DIRECTOR_PRESETS
            else 0,
        )
        if director_name == "(None)":
            director_profile = {}
        else:
            director_profile = DIRECTOR_PRESETS.get(director_name, {}).copy()
        st.session_state["director_name"] = director_name

        st.markdown("**Director profile (base):**")
        if director_profile:
            st.json(director_profile)
        else:
            st.write("_No director preset selected._")

    with col_dir_right:
        st.markdown("**Overrides (optional)**")
        override_camera = st.text_input(
            "Camera Movement Override",
            value=st.session_state.get("override_camera", ""),
        )
        st.session_state["override_camera"] = override_camera

        override_lighting = st.text_input(
            "Lighting Style Override",
            value=st.session_state.get("override_lighting", ""),
        )
        st.session_state["override_lighting"] = override_lighting

        override_mood = st.text_input(
            "Mood Override",
            value=st.session_state.get("override_mood", ""),
        )
        st.session_state["override_mood"] = override_mood

        override_extra = st.text_area(
            "Additional Style Notes",
            value=st.session_state.get("override_extra", ""),
            height=80,
        )
        st.session_state["override_extra"] = override_extra

        # Apply overrides to director_profile
        if director_profile:
            if override_camera.strip():
                director_profile["camera_movement"] = override_camera.strip()
            if override_lighting.strip():
                director_profile["lighting_style"] = override_lighting.strip()
            if override_mood.strip():
                director_profile["mood"] = override_mood.strip()
            if override_extra.strip():
                director_profile["extra_notes"] = override_extra.strip()

    # ----------------------
    # Branching logic
    # ----------------------
    branching = {
        "next": None,
        "on_success": None,
        "on_fail": None,
    }

    final_clip_id = st.session_state.get("clip_id", "")
    final_clip_type = st.session_state.get("clip_type", "flash")
    final_flash_role = st.session_state.get("flash_role")
    final_learning_language = st.session_state.get("learning_language", "en")
    final_cefr_level = st.session_state.get("cefr_level", "A1")
    final_engine_key = st.session_state.get("engine_key", DEFAULT_ENGINE_KEY)
    final_engine_cfg = ENGINE_REGISTRY.get(
        final_engine_key, ENGINE_REGISTRY[DEFAULT_ENGINE_KEY]
    )

    if final_clip_type != "flash":
        branching["next"] = st.session_state.get("next_clip_id") or None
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
        [t.strip() for t in st.session_state.get("target_phrases_raw", "").split(",") if t.strip()],
    )

    # Build engine-friendly prompt / negative prompt fields
    prompt_text = st.session_state.get("story", "").strip()
    negative_prompt = ""
    if not st.session_state.get("has_spoken_audio", False):
        negative_prompt = st.session_state.get("no_speech_prompt_hint", "").strip()

    start_image_filename = (
        st.session_state.get("start_image_filename", "").strip() or None
    )

    # Build clip JSON
    clip = {
        "clip_id": final_clip_id,
        "clip_type": final_clip_type,
        "learning_language": final_learning_language,
        "cefr_level": final_cefr_level,
        "story": st.session_state.get("story", ""),
        "prompt": prompt_text,
        "negative_prompt": negative_prompt,
        "target_phrases": [
            t.strip()
            for t in st.session_state.get("target_phrases_raw", "").split(",")
            if t.strip()
        ],
        "cefr_items": cefr_items_for_clip,
        "technical": {
            "width": width,
            "height": height,
            "frame_rate": st.session_state.get("fps", 16),
            "duration_sec": st.session_state.get("duration_sec", 6),
        },
        "start_image_filename": start_image_filename,
        "director": {
            "name": st.session_state.get("director_name", ""),
            "profile": director_profile,
        },
        "audio": {
            "has_spoken_audio": st.session_state.get("has_spoken_audio", False),
            "require_lip_sync": st.session_state.get("require_lip_sync", False),
            "no_speech_prompt_hint": st.session_state.get("no_speech_prompt_hint", ""),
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

    # Attach render_instructions into the clip JSON for downstream workers (WAN, Hunyuan, Flux, etc.)
    clip["render_instructions"] = render_instructions

    st.markdown("### 6. Clip JSON Preview")
    st.json(clip)

    st.markdown("### 7. Render Instructions")
    st.code(json.dumps(render_instructions, indent=2, ensure_ascii=False), language="json")

    col_save, col_note = st.columns([1, 2])
    with col_save:
        if st.button("💾 Save Clip JSON"):
            if not final_clip_id:
                st.error("Clip ID is required to save.")
            else:
                out_path = CLIPS_DIR / f"{final_clip_id}.json"
                try:
                    with out_path.open("w", encoding="utf-8") as f:
                        json.dump(clip, f, ensure_ascii=False, indent=2)
                    st.success(f"Saved to {out_path}")
                    # Mark CEFR items taught
                    mark_cefr_items_taught(final_learning_language, clip["target_phrases"])
                except Exception as e:
                    st.error(f"Failed to save clip JSON: {e}")

    with col_note:
        st.markdown(
            "_Rendering is currently handled by external workers (WAN 2.5 API on RunPod, "
            "local Hunyuan I2V pipeline, etc.). In the future, this button can directly trigger "
            "renders via API or CLI._"
        )


# ------------------------------------------------------------
# Flash Scene Planner (tab 2)
# ------------------------------------------------------------

def render_flash_scene_planner():
    st.header("Flash Scene Planner")

    st.markdown(
        """
This tab is a **higher-level view** of how flash clips chain together:

- Best path: **A1 → A2 → A3 → S**
- First fail path: **A1 → A2 → A3 → F1 → F1R → S** or **A1 → A2 → A3 → F1 → F1R → F2**
- Deeper fail paths: F2 → F2R → X, etc.

The actual branching rules are encoded in Writer Mode when you pick the flash role.
Here we could eventually show a visual graph of clips found in `/clips`.
        """
    )

    if st.button("Scan /clips and show flash scene graph"):
        flash_clips = []
        for p in CLIPS_DIR.glob("*.json"):
            try:
                with p.open("r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if data.get("clip_type") == "flash":
                flash_clips.append(data)

        if not flash_clips:
            st.info("No flash clips found yet in /clips.")
            return

        st.markdown(f"Found **{len(flash_clips)}** flash clips.")
        for clip in sorted(flash_clips, key=lambda c: c.get("clip_id", "")):
            cid = clip.get("clip_id", "")
            role = clip.get("flash_role", "")
            branching = clip.get("branching", {}) or {}
            st.markdown(f"#### {cid} ({role})")
            st.markdown(
                f"- Next: `{branching.get('next')}`\n"
                f"- On success: `{branching.get('on_success')}`\n"
                f"- On fail: `{branching.get('on_fail')}`"
            )


# ------------------------------------------------------------
# Edit & Commit (tab 3)
# ------------------------------------------------------------

def render_edit_and_commit():
    st.header("Edit & Commit Existing Clips")

    clip_files = sorted(CLIPS_DIR.glob("*.json"))
    if not clip_files:
        st.info("No clips found in /clips. Create some in Writer Mode first.")
        return

    selected_clip_path = st.selectbox(
        "Select a clip JSON to edit",
        options=clip_files,
        format_func=lambda p: p.name,
    )

    if not selected_clip_path:
        st.stop()

    try:
        with selected_clip_path.open("r", encoding="utf-8") as f:
            clip_data = json.load(f)
    except Exception as e:
        st.error(f"Failed to load JSON: {e}")
        st.stop()

    st.markdown("### Raw JSON")
    raw_text = st.text_area(
        "Edit JSON directly (be careful!)",
        value=json.dumps(clip_data, ensure_ascii=False, indent=2),
        height=400,
        key="edit_clip_json",
    )

    col_save, col_cancel = st.columns([1, 1])

    with col_save:
        if st.button("Save Changes to File"):
            try:
                new_data = json.loads(raw_text)
            except Exception as e:
                st.error(f"Invalid JSON: {e}")
            else:
                try:
                    with selected_clip_path.open("w", encoding="utf-8") as f:
                        json.dump(new_data, f, ensure_ascii=False, indent=2)
                    st.success(f"Saved changes to {selected_clip_path}")
                except Exception as e:
                    st.error(f"Failed to save changes: {e}")

    with col_cancel:
        st.markdown("_No undo! Make sure you keep backups in git or periodic snapshots._")


# ------------------------------------------------------------
# Entry point
# ------------------------------------------------------------

if __name__ == "__main__":
    main()
