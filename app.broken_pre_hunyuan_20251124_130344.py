#!/usr/bin/env python3
"""
TimeTrek Clip Builder / Director's Tool

This Streamlit app helps you:

- Define story clips (standalone, flash, branching, etc.)
- Specify technical metadata (duration, resolution, fps)
- Attach target phrases and CEFR metadata
- Choose a "director" preset from the Director's Bible
- Export a JSON clip spec for downstream rendering engines

It is intentionally engine-agnostic but carries enough metadata for:
- WAN 2.x (text-to-video)
- HunyuanVideo 1.5 I2V (image-to-video)
- Flux / SDXL text-to-image (future expansion)
- Local or remote ComfyUI workflows

"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any

import streamlit as st

# ---------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
CLIPS_DIR = ROOT_DIR / "clips"
DIRECTOR_PRESETS_PATH = ROOT_DIR / "director_presets" / "directors_bible.json"
CEFR_DATA_DIR = ROOT_DIR / "cefr"

CLIPS_DIR.mkdir(exist_ok=True, parents=True)

# Default engine key
DEFAULT_ENGINE_KEY = "wan2_5_text2video"

# ---------------------------------------------------------------------
# Engine registry
# ---------------------------------------------------------------------
# This is where we describe all engines the Script Tool knows about.
# Each engine entry can specify:
#   - label: human readable name
#   - mode: "t2v", "i2v", "t2i", etc.
#   - workflow_template: name or path of Comfy workflow template
#   - expected_output_ext: ".mp4", ".png", etc.
#   - notes: shown in UI to help the user

ENGINE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "wan2_5_text2video": {
        "label": "WAN 2.5 Text-to-Video (Primary Engine)",
        "mode": "t2v",
        "workflow_template": "wan2_5_t2v_default",
        "expected_output_ext": ".mp4",
        "notes": "Cloud WAN 2.5 text-to-video. Best for general gameplay clips.",
    },
    # Placeholder for Yue's WAN 2.2 / custom backends
    "wan2_2_backend": {
        "label": "WAN 2.2 Backend (Yue)",
        "mode": "t2v",
        "workflow_template": "wan2_2_custom",
        "expected_output_ext": ".mp4",
        "notes": "Reserved for Yue's WAN 2.2 backend integration.",
    },
    # HunyuanVideo 1.5 Image-to-Video via ComfyUI HYITV template
    "hunyuan_i2v_local": {
        "label": "HunyuanVideo 1.5 I2V (ComfyUI)",
        "mode": "i2v",
        "workflow_template": "HYITV",
        "expected_output_ext": ".mp4",
        "notes": (
            "Local ComfyUI workflow for HunyuanVideo 1.5 Image-to-Video. "
            "Uses a start still image, prompt, and technical settings from this clip."
        ),
    },
    # Future: Flux or SDXL text-to-image for storyboard / concept frames
    "flux1_dev_t2i": {
        "label": "Flux 1.0 Dev Text-to-Image (Storyboards)",
        "mode": "t2i",
        "workflow_template": "flux1_dev_t2i",
        "expected_output_ext": ".png",
        "notes": (
            "Future text-to-image engine for concept frames or comic panels. "
            "Currently a placeholder; will be wired to a ComfyUI or API endpoint."
        ),
    },
}

# ---------------------------------------------------------------------
# Utility: load JSON safely
# ---------------------------------------------------------------------


def load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


# ---------------------------------------------------------------------
# Load Director's Bible presets
# ---------------------------------------------------------------------


def load_director_presets() -> Dict[str, Dict[str, Any]]:
    default = {
        "Studio Default": {
            "camera_movement": "Locked off, occasional subtle pans",
            "color_grade": "Neutral cinematic grade",
            "lens_style": "35mm lens, mild depth of field",
            "lighting_style": "Soft key light with gentle fill",
            "mood": "Balanced, lightly dramatic",
        }
    }
    return load_json(DIRECTOR_PRESETS_PATH, default)


director_presets = load_director_presets()

# ---------------------------------------------------------------------
# CEFR Utilities
# ---------------------------------------------------------------------


def load_cefr_for_language(lang_code: str) -> Dict[str, Any]:
    path = CEFR_DATA_DIR / f"{lang_code}_cefr.json"
    return load_json(path, {})


def resolve_cefr_items_for_phrases(lang: str, phrases: List[str]) -> List[Dict[str, Any]]:
    """Look up CEFR metadata for each target phrase."""
    cefr_data = load_cefr_for_language(lang)
    phrase_map = cefr_data.get("phrases", {})
    items = []
    for p in phrases:
        meta = phrase_map.get(p)
        if meta:
            items.append(
                {
                    "phrase": p,
                    "cefr_level": meta.get("cefr_level", "A1"),
                    "notes": meta.get("notes", ""),
                }
            )
    return items


# ---------------------------------------------------------------------
# Streamlit App Layout
# ---------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="TimeTrek Clip Builder",
        layout="wide",
    )

    st.title("🎬 TimeTrek Clip Builder / Director's Tool")

    st.markdown(
        """
This tool helps you define **game-ready story clips** that can be rendered by different
video engines (WAN, Hunyuan, Flux, etc.), while keeping the same JSON schema.

**Recommended flash flow:**

- Best path: **A1 → A2 → A3 → S**
- First fail path: **A1 → A2 → A3 → F1 → F1R → S** or **A1 → A2 → A3 → F1 → F1R → F2**
- Deeper paths layer on additional fail and redemption variants.
        """
    )

    # ------------------------------------------------------------------
    # 1. Clip Metadata
    # ------------------------------------------------------------------
    st.markdown("### 1. Clip Metadata")
    col_left, col_right = st.columns(2)

    with col_left:
        clip_id = st.text_input(
            "Clip ID",
            key="clip_id",
            help="Unique identifier, e.g. flash_echo_intro_01_KyotoTori",
        )
        clip_type = st.selectbox(
            "Clip Type",
            options=["standalone", "flash", "cutscene"],
            index=1,
            key="clip_type",
        )

        flash_role = None
        if clip_type == "flash":
            flash_role = st.selectbox(
                "Flash Role",
                options=["A1", "A2", "A3", "F1", "F1R", "F2", "F2R", "S", "X"],
                index=0,
                key="flash_role",
                help=(
                    "A1/A2/A3 = ascending difficulty; F1/F2 = fail branches; "
                    "F1R/F2R = redemption; S = success; X = terminal failure."
                ),
            )

        next_clip_id = st.text_input(
            "Next Clip ID (Non-Flash or explicit branch fallback)",
            key="next_clip_id",
            help=(
                "For non-flash clips, this is the next clip in sequence. "
                "For flash, the system will suggest branching automatically "
                "based on role, but this can override if needed."
            ),
        )

    with col_right:
        learning_language = st.selectbox(
            "Learning Language",
            options=["en", "es", "fr", "de", "ja", "ko"],
            index=0,
            key="learning_language",
        )
        cefr_level = st.selectbox(
            "CEFR Level",
            options=["A1", "A2", "B1", "B2", "C1"],
            index=0,
            key="cefr_level",
        )

        st.markdown("#### Engine / Workflow")
        engine_key = st.selectbox(
            "Video Engine",
            options=list(ENGINE_REGISTRY.keys()),
            format_func=lambda k: ENGINE_REGISTRY[k]["label"],
            index=list(ENGINE_REGISTRY.keys()).index(DEFAULT_ENGINE_KEY)
            if DEFAULT_ENGINE_KEY in ENGINE_REGISTRY
            else 0,
            key="engine_key",
        )

        engine_cfg = ENGINE_REGISTRY[engine_key]
        st.caption(
            f"**Mode:** {engine_cfg['mode']} · "
            f"**Template:** {engine_cfg['workflow_template']} · "
            f"**Notes:** {engine_cfg['notes']}"
        )

    # ------------------------------------------------------------------
    # 2. Story & Target Phrases
    # ------------------------------------------------------------------
    st.markdown("### 2. Story & Target Phrases")

    col_story, col_targets = st.columns([2, 1])

    with col_story:
        story_text = st.text_area(
            "Clip Story / Shot Description",
            height=200,
            key="story",
            help=(
                "Describe what happens visually in this clip. "
                "This will be used as prompt text for text-to-video or image-to-video engines."
            ),
        )

    with col_targets:
        st.markdown("#### Target Phrases (Learning Focus)")
        targets_raw = st.text_area(
            "Comma-separated target phrases",
            key="target_phrases_raw",
            help="Example: Hello, my name is Echo.",
        )
        target_phrases = [t.strip() for t in targets_raw.split(",") if t.strip()]
        st.markdown("**Parsed Phrases:**")
        if target_phrases:
            for p in target_phrases:
                st.write(f"- {p}")
        else:
            st.write("_None yet._")

    # ------------------------------------------------------------------
    # 3. Visual & Technical Settings
    # ------------------------------------------------------------------
    col_left, col_right = st.columns(2)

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

    # ------------------------------------------------------------------
    # 4. Audio & Speech
    # ------------------------------------------------------------------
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
                "Used as a negative prompt when we do NOT plan to have speech in the video. "
                "For clips with voice acting, engines may ignore this."
            ),
        )

    # ------------------------------------------------------------------
    # 5. Director & Cinematic Style
    # ------------------------------------------------------------------
    st.markdown("### 5. Director / Cinematic Style")

    col_left, col_right = st.columns(2)

    with col_left:
        selected_director = st.selectbox(
            "Director Preset",
            options=list(director_presets.keys()),
            index=0,
            key="director_name",
        )
        st.markdown("Preset Profile:")
        st.json(director_presets.get(selected_director, {}))

    with col_right:
        st.markdown("Overrides (optional)")
        override_camera = st.text_input(
            "Camera Movement Override",
            value="",
            help="E.g. Slow dolly toward character, gentle parallax",
        )
        override_lighting = st.text_input(
            "Lighting Style Override",
            value="",
            help="E.g. Warm golden hour with soft shadows",
        )
        override_mood = st.text_input(
            "Mood Override",
            value="",
            help="E.g. Optimistic, inviting, gently dramatic",
        )
        override_extra = st.text_area(
            "Additional Style Notes",
            value="",
            help="Anything extra you want the director profile to emphasize.",
        )

    # ------------------------------------------------------------------
    # 6. Branching (Flash Clips)
    # ------------------------------------------------------------------
    st.markdown("### 6. Branching (Flash Clips)")

    st.markdown(
        """
**Flash flow overview:**
- Best path: **A1 → A2 → A3 → S**
- First fail path: **A1 → A2 → A3 → F1 → F1R → S** or **A1 → A2 → A3 → F1 → F1R → F2**
- Alternate endings: deeper fail paths (e.g., F2 → F2R → X).
        """
    )

    # ------------------------------------------------------------------
    # Build clip JSON in memory
    # ------------------------------------------------------------------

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
    final_engine_cfg = ENGINE_REGISTRY.get(
        final_engine_key, ENGINE_REGISTRY[DEFAULT_ENGINE_KEY]
    )

    # Branching logic
    branching: Dict[str, Any] = {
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

    # Build engine-friendly prompt / negative_prompt
    prompt_text = story_text.strip()
    negative_prompt = ""
    if not has_spoken_audio:
        negative_prompt = no_speech_prompt_hint.strip()

    start_image_filename = (
        st.session_state.get("start_image_filename", "").strip() or None
    )

    clip: Dict[str, Any] = {
        "clip_id": final_clip_id,
        "clip_type": final_clip_type,
        "learning_language": final_learning_language,
        "cefr_level": final_cefr_level,
        "story": story_text,
        "prompt": prompt_text,
        "negative_prompt": negative_prompt,
        "target_phrases": target_phrases,
        "cefr_items": cefr_items_for_clip,
        "technical": {
            "width": width,
            "height": height,
            "frame_rate": fps,
            "duration_sec": st.session_state.get("duration_sec", duration_sec),
        },
        # Image→video engines (Hunyuan I2V, etc.) can use this as the starting frame
        "start_image_filename": start_image_filename,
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

    # Make render_instructions discoverable in the clip JSON itself so
    # downstream workers (e.g. HYITV scene runner, WAN renderer) can see engine intent.
    clip["render_instructions"] = render_instructions

    # ------------------------------------------------------------------
    # UI: Preview + actions
    # ------------------------------------------------------------------
    st.markdown("### 7. Clip JSON Preview")
    st.json(clip)

    st.markdown("### 8. Render Instructions (for ComfyUI / Engines)")
    st.code(
        json.dumps(render_instructions, ensure_ascii=False, indent=2),
        language="json",
    )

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
                    st.success(f"Saved clip JSON to: {out_path}")
                except Exception as e:
                    st.error(f"Failed to save clip JSON: {e}")

    with col_runpod:
        st.markdown(
            "_Rendering is currently handled by external workers (WAN, Hunyuan, etc.). "
            "This button could be wired to trigger a render job via API or CLI._"
        )
        if st.button("📤 Export + Trigger Render (future)"):
            st.info(
                "In the current version, please manually trigger your render worker.\n\n"
                "- For WAN / cloud: use Yue's backend\n"
                "- For Hunyuan I2V: run `run_hyitv_scene.py` or `run_hyitv_from_clip.py` "
                "on the DO server, using the saved clip JSONs.\n"
            )


if __name__ == "__main__":
    main()
