import json
import random
from pathlib import Path

import requests
import streamlit as st

# ------------------------------------------------------------
# Config
# ------------------------------------------------------------

BASE_DIR = Path("/opt/timetrek")
CLIPS_DIR = BASE_DIR / "clips"
DIRECTOR_DIR = BASE_DIR / "director_presets"

RUNPOD_API_URL = "https://e1dubhdk3jetn4-8288.proxy.runpod.net"

CLIPS_DIR.mkdir(parents=True, exist_ok=True)
DIRECTOR_DIR.mkdir(parents=True, exist_ok=True)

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
# Comfy prompt builder
# ------------------------------------------------------------

def build_comfy_prompt_from_clip(clip: dict) -> dict:
    """
    Turn our TimeTrek clip dict into a minimal ComfyUI graph:

    - Node "2": WanTextToVideoApi
    - Node "7": SaveVideo
    """
    story = clip.get("story", "")

    # director.profile is a dict – stringify safely
    director_profile = clip.get("director", {}).get("profile", {})
    try:
        director_text = json.dumps(director_profile, ensure_ascii=False)
    except Exception:
        director_text = str(director_profile)

    # Combine story + director profile into a single positive prompt
    positive = (story + "\n\n" + director_text).strip()

    # Negative prompt: use hint to discourage speech / lipsync when needed
    audio_cfg = clip.get("audio", {})
    negative_parts = []
    if not audio_cfg.get("has_spoken_audio", False):
        hint = audio_cfg.get(
            "no_speech_prompt_hint",
            "no subtitles, no on-screen text, no visible mouth movement for speech",
        )
        negative_parts.append(hint)

    negative = ", ".join([p for p in negative_parts if p])

    technical = clip.get("technical", {})
    duration = int(technical.get("duration_sec", 5) or 5)

    size_label = "1080p: 16:9 (1920x1080)"  # hard-coded for now
    seed = random.randint(0, 2**31 - 1)

    wan_node_id = "2"
    save_node_id = "7"

    prompt = {
        wan_node_id: {
            "inputs": {
                "audio": None,
                "model": "wan2.5-t2v-preview",
                "prompt": positive,
                "negative_prompt": negative,
                "size": size_label,
                "duration": duration,
                "seed": seed,
                "control_after_generate": "randomize",
                "generate_audio": False,
                "prompt_extend": True,
                "watermark": False,
            },
            "class_type": "WanTextToVideoApi",
        },
        save_node_id: {
            "inputs": {
                # IMPORTANT: for Comfy, this must be [node_id, output_index]
                "video": [wan_node_id, 0],
                "filename_prefix": clip.get("clip_id", "tt_clip"),
                "format": "auto",
                "codec": "auto",
            },
            "class_type": "SaveVideo",
        },
    }

    return prompt


# ------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------

st.set_page_config(page_title="Time Trek Clip Builder", layout="wide")

st.title("🚀 TimeTrek Clip Builder")
st.caption("Create CEFR-tagged cinematic training clips for RunPod / ComfyUI.")

director_presets = load_director_presets()
director_names = list(director_presets.keys())

col_left, col_right = st.columns([2, 1])

# ============================
# 1. Clip Metadata
# ============================
with col_left:
    st.markdown("### 1. Clip Metadata")

    clip_id = st.text_input(
        "Clip ID (file name, no spaces)",
        value="flash_echo_intro_01_primary",
        help="Used as the JSON filename and as a stable ID.",
    )

    clip_type = st.selectbox(
        "Clip Type",
        options=["flash", "hero", "guild", "regenerate"],
        index=0,
    )

    cefr_level = st.selectbox(
        "CEFR Level",
        options=["A1", "A2", "B1", "B2", "C1", "C2"],
        index=0,
    )

# ============================
# 2. Story / Target Phrases
# ============================
with col_left:
    st.markdown("### 2. Story / Prompt")

    story_text = st.text_area(
        "Story or Prompt (what happens in this clip)",
        value=(
            "Cinematic 1612 Kyoto at dusk. A red torii gate overlooks the city. "
            "A lone samurai in blue and white hakama walks away from the camera, "
            "then turns and walks back toward the viewer."
        ),
        height=120,
    )

    target_phrases_raw = st.text_area(
        "Target Phrases (comma separated)",
        value="Hello, my name is Echo.",
        height=60,
        help="Phrases to be assessed or practiced in this scene.",
    )

    target_phrases = [p.strip() for p in target_phrases_raw.split(",") if p.strip()]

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
            value=6,
            step=1,
        )

    # Parse resolution safely
    try:
        base_res = resolution_label.split("(")[0].strip()  # "1280 x 720"
        width_str, height_str = [x.strip() for x in base_res.split("x")]
        width = int(width_str)
        height = int(height_str)
    except Exception:
        width, height = 1280, 720

# ============================
# 4. Director's Bible
# ============================
with col_right:
    st.markdown("### 4. Director's Bible")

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
        placeholder="E.g., 'slight film grain, anamorphic bokeh, subtle fog in distance'",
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
# 5. Audio / Speech Options
# ============================
with col_right:
    st.markdown("### 5. Audio & Speech")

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
        value="no subtitles, no on-screen text, no visible mouth movement for speech",
        help="Used to discourage characters from talking when we want silent reaction.",
    )

# ------------------------------------------------------------
# Build clip JSON in memory
# ------------------------------------------------------------

director_profile = current_profile.copy()
if override_camera.strip():
    director_profile["camera_movement"] = override_camera.strip()
if override_lighting.strip():
    director_profile["lighting_style"] = override_lighting.strip()
if override_mood.strip():
    director_profile["mood"] = override_mood.strip()
if override_extra.strip():
    director_profile["extra"] = override_extra.strip()

clip = {
    "clip_id": clip_id,
    "clip_type": clip_type,
    "cefr_level": cefr_level,
    "story": story_text,
    "target_phrases": target_phrases,
    "technical": {
        "width": width,
        "height": height,
        "frame_rate": fps,
        "duration_sec": duration_sec,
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
}

render_instructions = {
    "engine": "wan2.5",
    "comfy_workflow_template": "Wan_TT_Base",
    "clip_id": clip_id,
    "expected_output": f"{clip_id}.mp4",
    "notes": "WAN text-to-video via WanTextToVideoApi + SaveVideo.",
}

# ------------------------------------------------------------
# UI: Preview + actions
# ------------------------------------------------------------

st.markdown("### 6. Clip JSON Preview")
st.json(clip)

st.markdown("### 7. Render Instructions (for ComfyUI)")
st.code(json.dumps(render_instructions, ensure_ascii=False, indent=2), language="json")

st.markdown("### 8. Actions")

col_save, col_runpod = st.columns(2)

with col_save:
    if st.button("💾 Save Clip JSON"):
        if not clip_id.strip():
            st.error("Clip ID is required to save.")
        else:
            out_path = CLIPS_DIR / f"{clip_id}.json"
            try:
                with out_path.open("w", encoding="utf-8") as f:
                    json.dump(clip, f, ensure_ascii=False, indent=2)
                st.success(f"Saved clip to {out_path}")
            except Exception as e:
                st.error(f"Error saving clip JSON: {e}")

with col_runpod:
    if st.button("🚀 Send to RunPod / ComfyUI"):
        if not clip_id.strip():
            st.error("Clip ID is required before sending.")
        else:
            try:
                comfy_prompt = build_comfy_prompt_from_clip(clip)
                payload = {"prompt": comfy_prompt}

                st.write("Sending prompt to Render API...")
                resp = requests.post(
                    f"{RUNPOD_API_URL}/render",
                    json=payload,
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
                st.success(f"Sent to RunPod. Client ID: {data.get('client_id')}")
                st.json(data)
            except Exception as e:
                st.error(f"Error sending to RunPod: {e}")

