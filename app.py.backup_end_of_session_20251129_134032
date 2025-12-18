#!/usr/bin/env python3
"""
TimeTrek Scripting Tool - WAN 2.2 Only
Streamlit app for creating Flash Video missions for language learning.

Architecture: All video and image generation uses WAN 2.2 models.
No Hunyuan, no Flux, no WAN 2.5 API.
"""

import streamlit as st
from rendered_videos_tab import rendered_videos_tab
import json
import os
import subprocess
import uuid
import random
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import openai

# ============================================================
# CONFIGURATION
# ============================================================

# Directories
BASE_DIR = Path("/opt/timetrek")
MISSIONS_DIR = BASE_DIR / "missions"
CLIPS_DIR = BASE_DIR / "clips"
TEMPLATES_DIR = BASE_DIR / "templates"

# Create directories if they don't exist
for dir_path in [MISSIONS_DIR, CLIPS_DIR, TEMPLATES_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# WAN 2.2 Engine Registry
ENGINE_REGISTRY: Dict[str, dict] = {
    "wan22_t2v_14b_60fps": {
        "label": "Wan 2.2 — T2V 14B (60 FPS)",
        "mode": "video",
        "workflow_template": "Wan2.2_T2V_60FPS",
        "notes": "Local Wan 2.2 text-to-video, 14B model, 60 FPS workflow.",
        "expected_output_ext": ".mp4",
    },
    "wan22_i2v_14b_60fps": {
        "label": "Wan 2.2 — I2V 14B (60 FPS)",
        "mode": "video",
        "workflow_template": "Wan2.2_I2V_60FPS",
        "notes": "Local Wan 2.2 image-to-video, 14B model, 60 FPS workflow.",
        "expected_output_ext": ".mp4",
    },
    "wan22_t2v_5b_60fps": {
        "label": "Wan 2.2 — T2V 5B (fast, 60 FPS)",
        "mode": "video",
        "workflow_template": "Wan2.2_5B_T2V_60FPS",
        "notes": "Local Wan 2.2 text-to-video, 5B model (faster, lower quality), 60 FPS.",
        "expected_output_ext": ".mp4",
    },
    "wan22_i2v_5b_60fps": {
        "label": "Wan 2.2 — I2V 5B (fast, 60 FPS)",
        "mode": "video",
        "workflow_template": "Wan2.2_5B_I2V_60FPS",
        "notes": "Local Wan 2.2 image-to-video, 5B model (faster), 60 FPS.",
        "expected_output_ext": ".mp4",
    },
    "wan22_t2i_image": {
        "label": "Wan 2.2 — Text to Image",
        "mode": "image",
        "workflow_template": "Wan2.2_Text-To-Image",
        "notes": "Local Wan 2.2 text-to-image workflow.",
        "expected_output_ext": ".png",
    },
}

DEFAULT_ENGINE_KEY = "wan22_t2v_14b_60fps"

# ============================================================
# WAN 2.2 DISPATCHER FUNCTIONS
# ============================================================


def load_director_styles():
    """Load director style presets"""
    styles_path = Path("/opt/timetrek/templates/director_styles.json")
    if styles_path.exists():
        with open(styles_path, 'r') as f:
            return json.load(f)
    return {}

def build_cinematic_prompt(clip_data: dict, director_style_key: str = "cinematic_theatrical_1612") -> str:
    """
    Build a complete WAN-optimized prompt from clip data and director style
    
    Combines:
    - Period context (1612 Kyoto)
    - Director style (camera, lighting, composition, etc.)
    - Clip visual description
    - Motion emphasis
    - Negative prompt
    """
    styles = load_director_styles()
    style = styles.get(director_style_key, {})
    
    # Base prompt components
    prompt_parts = []
    
    # Period context (for 1612 Kyoto styles)
    if "period_context" in style:
        prompt_parts.append(style["period_context"])
    
    # User's visual description (the core content)
    visual_desc = clip_data.get("visual_description", "")
    if visual_desc:
        prompt_parts.append(f"Scene: {visual_desc}")
    
    # Motion emphasis
    motion = clip_data.get("motion_emphasis", "")
    if motion:
        prompt_parts.append(f"Motion: {motion}")
    
    # Director style components
    style_parts = []
    if style.get("camera"):
        style_parts.append(f"Camera: {style['camera']}")
    if style.get("lens"):
        style_parts.append(f"Lens: {style['lens']}")
    if style.get("lighting"):
        style_parts.append(f"Lighting: {style['lighting']}")
    if style.get("composition"):
        style_parts.append(f"Composition: {style['composition']}")
    if style.get("color_grade"):
        style_parts.append(f"Color Grade: {style['color_grade']}")
    if style.get("motion"):
        style_parts.append(f"Style Motion: {style['motion']}")
    
    if style_parts:
        prompt_parts.append("\n[CINEMATIC STYLE]\n" + "\n".join(style_parts))
    
    # Combine all parts
    full_prompt = "\n".join(prompt_parts)
    
    return full_prompt

def get_negative_prompt(director_style_key: str = "cinematic_theatrical_1612") -> str:
    """Get the negative prompt for a director style"""
    styles = load_director_styles()
    style = styles.get(director_style_key, {})
    return style.get("negative_prompt", "low quality, blurry, distorted, static")

def get_recommended_engine(director_style_key: str = "cinematic_theatrical_1612") -> str:
    """Get the recommended engine for a director style"""
    styles = load_director_styles()
    style = styles.get(director_style_key, {})
    return style.get("recommended_engine", "wan22_t2v_14b_60fps")


def get_ai_clip_suggestion(scene_context, clip_position, target_phrases, director_style="cinematic_theatrical_1612"):
    """Get AI-powered visual description suggestion for a clip"""
    from openai import OpenAI
    import traceback
    
    # Get API key from session state
    api_key = st.session_state.get("openai_api_key", "")
    if not api_key:
        return {"error": "OpenAI API key not set. Add it in the sidebar settings."}
    
    try:
        import httpx
        # Create client with UTF-8 encoding support
        http_client = httpx.Client(headers={"Content-Type": "application/json; charset=utf-8"})
        client = OpenAI(api_key=api_key, http_client=http_client, max_retries=2)
    except Exception as e:
        return {"error": f"OpenAI client error: {str(e)}\n{traceback.format_exc()}"}
    
    # Load director style info
    styles = load_director_styles()
    style_info = styles.get(director_style, {})
    
    # Build prompt for GPT
    system_prompt = f"""You are a cinematic director creating 2-4 second Flash Video clips for language learning.

Director Style: {style_info.get('name', 'Cinematic Theatrical 1612')}
Period: 1612 Kyoto, Japan
Camera: {style_info.get('camera', 'Graceful dolly movements')}
Lighting: {style_info.get('lighting', 'Soft warm firelight')}

Create a VISUAL ONLY description (no dialogue, no text). Focus on:
- Motion and action that can be seen
- Cultural details and period accuracy
- Clear visual cues for the target vocabulary
- Cinematic composition and movement

Keep it concise (2-3 sentences max) and filmable."""

    user_prompt = f"""Scene Context: {scene_context}

Clip Position: {clip_position}
Target Words to Visually Teach: {', '.join(target_phrases) if target_phrases else 'None'}

Write a 2-4 second visual clip description that cinematically shows these target words through motion and visual storytelling."""

    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=200,
            temperature=0.7
        )
        
        suggestion = response.choices[0].message.content.strip()
        return {"suggestion": suggestion}
    
    except Exception as e:
        import traceback
        full_error = f"{str(e)}\n\nFull traceback:\n{traceback.format_exc()}"
        return {"error": full_error}


def render_clip_via_engine(clip_data: dict) -> dict:
    render_cfg = clip_data.get("render", {}) or {}
    engine_key = render_cfg.get("engine_key") or st.session_state.get(
        "engine_key", DEFAULT_ENGINE_KEY
    )
    if engine_key not in ENGINE_REGISTRY:
        return {"status": "error", "error": f"Engine '{engine_key}' is not recognized."}
    return call_wan_local_pipeline(clip_data, engine_key=engine_key)


def call_wan_local_pipeline(clip_data: dict, engine_key: str) -> dict:
    try:
        clip_id = clip_data.get("clip_id") or f"clip_{uuid.uuid4().hex[:8]}"
    except Exception:
        clip_id = f"clip_{random.randint(0, 999999):06d}"
    
    job_path = CLIPS_DIR / f"{clip_id}_{engine_key}_temp.json"
    try:
        with job_path.open("w", encoding="utf-8") as f:
            json.dump(clip_data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        return {"status": "error", "error": f"Failed to write job JSON: {e}"}

    try:
        # Determine which runner script to use
        runner_script = "run_wan22_t2v_from_clip.py"  # Default WAN 2.2 T2V
        if "i2v" in engine_key:
            runner_script = "run_wan22_i2v_from_clip.py"
        elif "t2i" in engine_key or "image" in engine_key:
            runner_script = "run_wan22_t2i_from_clip.py"
        
        runner_path = f"/root/time-trek-video-pipeline/{runner_script}"
        
        # Get RunPod endpoint
        endpoint = st.session_state.get("runpod_endpoint", "hsff3o7135wk1d-8188.proxy.runpod.net")
        
        result = subprocess.run(
            ["python3", runner_path, str(job_path), endpoint],
            capture_output=True, text=True, timeout=300
        )
        stdout = result.stdout or ""
        stderr = result.stderr or ""
    
        prompt_id = None
        m = re.search(r'"prompt_id"\s*:\s*"([^"]+)"', stdout)
        if m:
            prompt_id = m.group(1)
    
        try:
            job_path.unlink()
        except Exception:
            pass
    
        if result.returncode != 0:
            return {"status": "error", "error": stderr or "Pipeline failed", "stdout": stdout}
        return {"status": "success", "prompt_id": prompt_id or "unknown", "stdout": stdout}
    except subprocess.TimeoutExpired:
        return {"status": "error", "error": "Pipeline timed out (300s)."}
    except Exception as e:
        return {"status": "error", "error": f"Pipeline error: {e}"}



# ============================================================
# HELPER FUNCTIONS
# ============================================================

def validate_clip_data(clip_data: dict) -> tuple:
    if not clip_data.get("clip_id"):
        return False, "clip_id is required"
    if not clip_data.get("visual_description"):
        return False, "visual_description is required"
    return True, ""


def save_clip_json(clip_data: dict) -> bool:
    clip_id = clip_data.get("clip_id")
    if not clip_id:
        return False
    try:
        clip_path = CLIPS_DIR / f"{clip_id}.json"
        with clip_path.open("w", encoding="utf-8") as f:
            json.dump(clip_data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        st.error(f"Failed to save clip: {e}")
        return False


def load_clip_files() -> List[dict]:
    clips = []
    for clip_file in CLIPS_DIR.glob("*.json"):
        if "_temp" in clip_file.name:
            continue
        try:
            with clip_file.open("r", encoding="utf-8") as f:
                clip_data = json.load(f)
                if isinstance(clip_data, dict) and clip_data.get("clip_id"):
                    clips.append(clip_data)
        except Exception:
            pass
    return clips

def save_mission_json(mission_id: str, mission_data: dict) -> bool:
    try:
        mission_path = MISSIONS_DIR / f"{mission_id}.json"
        with mission_path.open("w", encoding="utf-8") as f:
            json.dump(mission_data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        st.error(f"Failed to save mission: {e}")
        return False


def load_mission_files() -> List[dict]:
    missions = []
    for mission_file in MISSIONS_DIR.glob("*.json"):
        try:
            with mission_file.open("r", encoding="utf-8") as f:
                missions.append(json.load(f))
        except Exception:
            pass
    return missions

def get_mission_progress(mission_id: str) -> dict:
    """
    Get progress stats for a mission.
    Returns dict with scene progress and overall completion.
    """
    if "scene_breakdown" not in st.session_state:
        return {"total_clips": 0, "written_clips": 0, "scenes": []}
    
    scene_breakdown = st.session_state["scene_breakdown"]
    scenes = scene_breakdown.get("scenes", [])
    
    all_clips = load_clip_files()
    mission_clips = [c for c in all_clips if c.get("mission_id") == mission_id]
    
    total_clips = len(scenes) * 9  # 9 clips per scene
    written_clips = len(mission_clips)
    
    scene_progress = []
    for scene in scenes:
        scene_id = scene["scene_id"]
        scene_clips = [c for c in mission_clips if c.get("scene_id") == scene_id]
        scene_progress.append({
            "scene_id": scene_id,
            "scene_number": scene["scene_number"],
            "title": scene["title"],
            "clips_written": len(scene_clips),
            "total_clips": 9
        })
    
    return {
        "total_clips": total_clips,
        "written_clips": written_clips,
        "completion_pct": (written_clips / total_clips * 100) if total_clips > 0 else 0,
        "scenes": scene_progress
    }



# ============================================================
# CEFR VOCABULARY FUNCTIONS
# ============================================================

# CEFR directory
CEFR_DIR = BASE_DIR / "cefr"

def load_cefr_for_language(lang: str) -> dict:
    """
    Load CEFR data for a language.
    Returns: {"language": "en", "items": [...]}
    """
    cefr_file = CEFR_DIR / f"{lang}.json"
    
    if not cefr_file.exists():
        st.warning(f"CEFR file not found: {cefr_file}")
        return {"language": lang, "items": []}
    
    try:
        with cefr_file.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error loading CEFR data for {lang}: {e}")
        return {"language": lang, "items": []}


def get_motion_teachable_words(
    lang: str,
    level_start: str,
    level_end: str,
    exclude_taught: bool = True,
    exclude_words: List[str] = None
) -> List[dict]:
    """
    Get motion-teachable words within CEFR range.
    
    Args:
        lang: Language code (e.g., 'en', 'ja')
        level_start: Starting CEFR level (e.g., 'A1')
        level_end: Ending CEFR level (e.g., 'A2')
        exclude_taught: If True, exclude items with taught=true
        exclude_words: Additional words to exclude (e.g., already used in mission)
    
    Returns:
        List of CEFR item dicts
    """
    if exclude_words is None:
        exclude_words = []
    
    data = load_cefr_for_language(lang)
    levels = ["A1", "A2", "B1", "B2", "C1", "C2"]
    
    try:
        start_idx = levels.index(level_start)
        end_idx = levels.index(level_end)
    except ValueError:
        st.error(f"Invalid CEFR levels: {level_start} - {level_end}")
        return []
    
    target_levels = levels[start_idx:end_idx + 1]
    exclude_words_lower = [w.lower() for w in exclude_words]
    
    # Filter for motion-teachable items
    # Use motion_teachable flag if exists, otherwise filter by type
    filtered = [
        item for item in data.get("items", [])
        if item["level"] in target_levels
        and (
            item.get("motion_teachable", False) or  # Use flag if it exists
            item.get("type") in ["verb", "action"]   # Otherwise filter by type
        )
        and (not exclude_taught or not item.get("taught", False))
        and item["text"].lower() not in exclude_words_lower
    ]
    
    return filtered


def mark_cefr_items_taught(lang: str, phrases: List[str]) -> None:
    """
    Mark CEFR items as taught when a clip using them is saved.
    
    Args:
        lang: Language code
        phrases: List of phrases that were taught (from clip target_phrases)
    """
    if not phrases:
        return
    
    data = load_cefr_for_language(lang)
    phrases_lower = [p.lower() for p in phrases]
    
    updated = False
    for item in data.get("items", []):
        if item["text"].lower() in phrases_lower:
            if not item.get("taught", False):
                item["taught"] = True
                updated = True
    
    if updated:
        cefr_file = CEFR_DIR / f"{lang}.json"
        try:
            with cefr_file.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            st.error(f"Error saving CEFR data: {e}")


def resolve_cefr_items_for_phrases(lang: str, phrases: List[str]) -> List[dict]:
    """
    Look up CEFR metadata for given phrases.
    Used when creating clips to enrich them with CEFR data.
    
    Args:
        lang: Language code
        phrases: List of phrases to look up
    
    Returns:
        List of matching CEFR items (or partial matches if not found)
    """
    data = load_cefr_for_language(lang)
    phrases_lower = [p.lower() for p in phrases]
    
    resolved = []
    for phrase in phrases:
        phrase_lower = phrase.lower()
        # Try to find exact match
        match = next(
            (item for item in data.get("items", []) if item["text"].lower() == phrase_lower),
            None
        )
        
        if match:
            resolved.append(match)
        else:
            # Create placeholder if not found in CEFR database
            resolved.append({
                "text": phrase,
                "level": "unknown",
                "topics": [],
                "taught": False
            })
    
    return resolved


def assign_vocabulary_to_scenes(
    scene_breakdown: dict,
    language: str,
    level_start: str,
    level_end: str
) -> dict:
    """
    Assign CEFR vocabulary to scenes from OpenAI breakdown.
    
    OpenAI gives us key_visual_actions per scene (e.g., ["walk", "open", "turn"]).
    This function matches those actions to CEFR items and assigns them.
    
    Args:
        scene_breakdown: Scene breakdown from OpenAI with key_visual_actions
        language: Target language code (e.g., 'en')
        level_start: Starting CEFR level
        level_end: Ending CEFR level
    
    Returns:
        Updated scene_breakdown with suggested_vocabulary filled in
    """
    scenes = scene_breakdown.get("scenes", [])
    used_words = []
    
    for scene in scenes:
        key_actions = scene.get("key_visual_actions", [])
        
        if not key_actions:
            scene["suggested_vocabulary"] = []
            continue
        
        # Get available motion-teachable words
        available = get_motion_teachable_words(
            language,
            level_start,
            level_end,
            exclude_taught=False,  # Don't exclude taught items - we may reuse
            exclude_words=used_words
        )
        
        if not available:
            st.warning(f"No CEFR words available for scene {scene.get('scene_number')}")
            scene["suggested_vocabulary"] = []
            continue
        
        assigned = []
        
        # Try to match key actions from OpenAI to CEFR database
        for action in key_actions[:3]:  # Limit to 3 words per scene
            action_lower = action.lower()
            
            # Try exact match first
            match = next(
                (w for w in available if w["text"].lower() == action_lower),
                None
            )
            
            if match:
                assigned.append(match)
                used_words.append(match["text"])
                # Remove from available to avoid reuse
                available = [w for w in available if w["text"] != match["text"]]
            else:
                # If no exact match, take next available word
                if available:
                    word = available.pop(0)
                    assigned.append(word)
                    used_words.append(word["text"])
        
        scene["suggested_vocabulary"] = assigned
    
    return scene_breakdown



# ============================================================
# OPENAI INTEGRATION
# ============================================================

def generate_scenes_with_openai(mission_story: str, language: str, cefr_start: str, cefr_end: str) -> dict:
    """Use OpenAI to generate 7-10 scenes with motion-teachable actions."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {"error": "OPENAI_API_KEY not set", "scenes": []}
    
    client = openai.OpenAI(api_key=api_key)
    
    prompt = f"""Break this story into 7-10 scenes for motion-only video clips (2-4 sec each, NO dialog).

STORY:
{mission_story}

Each scene needs:
- title (short, descriptive)
- narrative_summary (1-2 sentences)
- key_visual_actions (3 simple verbs - physical actions only, like "enter", "sit", "pick up")
- duration_estimate_sec: 12
- suggested_clip_count: 9

CEFR: {cefr_start}-{cefr_end}, Language: {language}

Return ONLY valid JSON:
{{"recommended_scene_count": 8, "scenes": ["title": "...", "narrative_summary": "...", "key_visual_actions": ["...", "...", "..."], "duration_estimate_sec": 12, "suggested_clip_count": 9]}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a language learning expert. Output only valid JSON."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.7
        )
        
        result = json.loads(response.choices[0].message.content)
        
        for i, scene in enumerate(result.get("scenes", []), 1):
            scene["scene_id"] = f"scene_{i:02d}"
            scene["scene_number"] = i
            if "suggested_vocabulary" not in scene:
                scene["suggested_vocabulary"] = []
        
        return result
    except Exception as e:
        return {"error": f"OpenAI error: {str(e)}", "scenes": []}

# ============================================================
# STREAMLIT UI - TAB 1: MISSION PLANNER (ENHANCED)
# ============================================================

def mission_planner_tab():
    st.header("📖 Mission Planner")
    st.info("Mission-First Workflow: Write your complete mission story, then AI will break it into scenes.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        mission_id = st.text_input("Mission ID", value=st.session_state.get("mission_id", "kyoto_time_rift_01"))
        st.session_state["mission_id"] = mission_id
        
        mission_title = st.text_input("Mission Title", value=st.session_state.get("mission_title", "The Kyoto Time Rift"))
        st.session_state["mission_title"] = mission_title
        
        mission_story = st.text_area(
            "Mission Story (500-1000 words)",
            value=st.session_state.get("mission_story", ""),
            height=400,
            placeholder="Write your complete mission narrative..."
        )
        st.session_state["mission_story"] = mission_story
    
    with col2:
        learning_language = st.selectbox("Learning Language", ["en", "ja", "es", "fr", "de", "zh"], index=0)
        st.session_state["learning_language"] = learning_language
        
        cefr_start = st.selectbox("CEFR Range Start", ["A1", "A2", "B1", "B2", "C1", "C2"], index=0)
        st.session_state["cefr_start"] = cefr_start
        
        cefr_end = st.selectbox("CEFR Range End", ["A1", "A2", "B1", "B2", "C1", "C2"], index=1)
        st.session_state["cefr_end"] = cefr_end
        
        word_count = len(mission_story.split()) if mission_story else 0
        st.metric("Word Count", word_count)
        
        # Save Story button (NEW)
        st.markdown("---")
        if st.button("💾 Save Story", use_container_width=True):
            if not mission_story.strip():
                st.error("⚠️ Please write a mission story first.")
            else:
                mission_data = {
                    "mission_id": mission_id,
                    "mission_title": mission_title,
                    "learning_language": learning_language,
                    "cefr_range_start": cefr_start,
                    "cefr_range_end": cefr_end,
                    "story_text": mission_story,
                    "scene_breakdown": st.session_state.get("scene_breakdown", None),
                    "created_date": st.session_state.get("created_date", datetime.now().isoformat()),
                    "last_saved": datetime.now().isoformat(),
                    "status": "story_written" if not st.session_state.get("scene_breakdown") else "scenes_generated"
                }
                if save_mission_json(mission_id, mission_data):
                    st.success(f"✅ Story saved! ({word_count} words)")
                    st.caption(f"Saved at: {datetime.now().strftime('%I:%M %p')}")
        
        st.markdown("---")
        
        if st.button("🔍 Analyze Story", use_container_width=True):
            if word_count < 100:
                st.warning("Story is too short. Aim for 500-1000 words.")
            elif word_count > 2000:
                st.warning("Story is quite long. Consider breaking into multiple missions.")
            else:
                estimated_scenes = max(7, min(10, word_count // 100))
                st.success(f"✅ Story length looks good! Estimated {estimated_scenes} scenes.")
        
        st.markdown("---")
        
        if st.button("✨ Generate Scenes", use_container_width=True, type="primary"):
            if not mission_story.strip():
                st.error("⚠️ Please write a mission story first.")
            else:
                with st.spinner("🤖 AI is analyzing your story..."):
                    st.warning("⚠️ OpenAI integration not yet implemented. Showing placeholder.")
                # Call OpenAI to generate scenes
                scene_breakdown = generate_scenes_with_openai(
                    mission_story,
                    learning_language,
                    cefr_start,
                    cefr_end
                )
                
                # Check for errors
                if "error" in scene_breakdown:
                    st.error(f"❌ {scene_breakdown['error']}")
                    # Fallback to placeholder
                    scene_breakdown = {
                    "recommended_scene_count": 8,
                    "scenes": [
                        {
                            "scene_id": f"scene_{i:02d}",
                            "scene_number": i,
                            "title": f"Scene {i}",
                            "narrative_summary": f"Summary of scene {i}",
                            "key_visual_actions": ["walk", "look", "open"],
                            "suggested_vocabulary": [],
                            "duration_estimate_sec": 12,
                            "suggested_clip_count": 9
                        }
                        for i in range(1, 9)
                    ]
                }
                
                # Assign CEFR vocabulary
                scene_breakdown = assign_vocabulary_to_scenes(
                    scene_breakdown,
                    learning_language,
                    cefr_start,
                    cefr_end
                )
                
                st.session_state["scene_breakdown"] = scene_breakdown
                st.session_state["created_date"] = datetime.now().isoformat()
                st.success(f"✅ Generated {len(scene_breakdown['scenes'])} scenes with CEFR vocabulary!")

    # Load existing missions section (NEW)
    st.markdown("---")
    st.subheader("📂 Load Existing Mission")
    
    missions = load_mission_files()
    if missions:
        # Sort by last_saved if available, otherwise created_date
        missions_sorted = sorted(
            missions,
            key=lambda m: m.get("last_saved", m.get("created_date", "")),
            reverse=True
        )
        
        col_load1, col_load2 = st.columns([2, 1])
        
        with col_load1:
            mission_options = [f"{m['mission_id']} - {m['mission_title']}" for m in missions_sorted]
            selected_mission_idx = st.selectbox("Select Mission to Load", range(len(mission_options)), format_func=lambda i: mission_options[i])
        
        with col_load2:
            if st.button("📂 Load Mission", use_container_width=True):
                selected_mission = missions_sorted[selected_mission_idx]
                st.session_state["mission_id"] = selected_mission["mission_id"]
                st.session_state["mission_title"] = selected_mission["mission_title"]
                st.session_state["mission_story"] = selected_mission.get("story_text", "")
                st.session_state["learning_language"] = selected_mission.get("learning_language", "en")
                st.session_state["cefr_start"] = selected_mission.get("cefr_range_start", "A1")
                st.session_state["cefr_end"] = selected_mission.get("cefr_range_end", "A2")
                st.session_state["scene_breakdown"] = selected_mission.get("scene_breakdown")
                st.session_state["created_date"] = selected_mission.get("created_date")
                st.success(f"✅ Loaded mission: {selected_mission['mission_title']}")
                st.rerun()
        
        # Show preview of selected mission
        selected_mission = missions_sorted[selected_mission_idx]
        with st.expander("Preview Mission"):
            st.write(f"**ID:** {selected_mission['mission_id']}")
            st.write(f"**Language:** {selected_mission.get('learning_language', 'N/A')}")
            st.write(f"**CEFR:** {selected_mission.get('cefr_range_start', 'N/A')} - {selected_mission.get('cefr_range_end', 'N/A')}")
            if selected_mission.get("last_saved"):
                st.write(f"**Last Saved:** {selected_mission['last_saved']}")
            story_preview = selected_mission.get("story_text", "No story text")[:200] + "..."
            st.write(f"**Story Preview:** {story_preview}")
            
            has_scenes = selected_mission.get("scene_breakdown") is not None
            st.write(f"**Scenes Generated:** {'✅ Yes' if has_scenes else '❌ No'}")
            if has_scenes:
                scene_count = len(selected_mission["scene_breakdown"].get("scenes", []))
                st.write(f"**Scene Count:** {scene_count}")
    else:
        st.info("No saved missions found. Create your first mission above!")
    
    # Display scene breakdown if it exists
    if "scene_breakdown" in st.session_state:
        st.markdown("---")
        st.subheader("📋 Scene Breakdown")
        
        scene_breakdown = st.session_state["scene_breakdown"]
        
        for scene in scene_breakdown["scenes"]:
            with st.expander(f"Scene {scene['scene_number']}: {scene['title']}"):
                st.write(f"**Narrative:** {scene['narrative_summary']}")
                st.write(f"**Key Actions:** {', '.join(scene['key_visual_actions'])}")
                st.write("**Suggested Vocabulary:**")
                for vocab in scene["suggested_vocabulary"]:
                    st.write(f"- **{vocab['text']}** ({vocab['level']}) - {vocab['visual_cue']}")
        
        st.markdown("---")
        col_save, col_continue = st.columns(2)
        
        with col_save:
            if st.button("💾 Save Mission with Scenes", use_container_width=True):
                mission_data = {
                    "mission_id": mission_id,
                    "mission_title": mission_title,
                    "learning_language": learning_language,
                    "cefr_range_start": cefr_start,
                    "cefr_range_end": cefr_end,
                    "story_text": mission_story,
                    "scene_breakdown": scene_breakdown,
                    "created_date": st.session_state.get("created_date", datetime.now().isoformat()),
                    "last_saved": datetime.now().isoformat(),
                    "status": "scenes_generated"
                }
                if save_mission_json(mission_id, mission_data):
                    st.success(f"✅ Mission saved with {len(scene_breakdown['scenes'])} scenes!")
        
        with col_continue:
            if st.button("➡️ Continue to Scene Builder", use_container_width=True, type="primary"):
                # Auto-save before continuing
                mission_data = {
                    "mission_id": mission_id,
                    "mission_title": mission_title,
                    "learning_language": learning_language,
                    "cefr_range_start": cefr_start,
                    "cefr_range_end": cefr_end,
                    "story_text": mission_story,
                    "scene_breakdown": scene_breakdown,
                    "created_date": st.session_state.get("created_date", datetime.now().isoformat()),
                    "last_saved": datetime.now().isoformat(),
                    "status": "scenes_generated"
                }
                save_mission_json(mission_id, mission_data)
                st.session_state["active_tab"] = 1
                st.rerun()

# ============================================================
# STREAMLIT UI - TAB 2: SCENE BUILDER (ENHANCED)
# ============================================================

def scene_builder_tab():
    # OpenAI API Key in sidebar
    with st.sidebar:
        st.markdown("---")
        st.subheader("🤖 AI Settings")
        api_key_input = st.text_input(
            "OpenAI API Key",
            type="password",
            value=st.session_state.get("openai_api_key", ""),
            help="Enter your OpenAI API key for AI-powered suggestions"
        )
        if api_key_input:
            st.session_state["openai_api_key"] = api_key_input
            st.success("✅ API key set!")
        st.markdown("---")
    
    st.header("🎬 Scene Builder")

    if "scene_breakdown" not in st.session_state:
        st.warning("⚠️ No mission loaded. Please go to Mission Planner first.")
        
        st.markdown("---")
        st.subheader("Load Existing Mission")
        missions = load_mission_files()
        if missions:
            mission_options = [m["mission_id"] for m in missions]
            selected_mission_id = st.selectbox("Select Mission", mission_options)
            
            if st.button("Load Mission"):
                selected_mission = next(m for m in missions if m["mission_id"] == selected_mission_id)
                st.session_state["mission_id"] = selected_mission["mission_id"]
                st.session_state["mission_title"] = selected_mission["mission_title"]
                st.session_state["scene_breakdown"] = selected_mission["scene_breakdown"]
                st.success(f"✅ Loaded mission: {selected_mission['mission_title']}")
                st.rerun()
        else:
            st.info("No saved missions found.")
        return

    scene_breakdown = st.session_state["scene_breakdown"]
    scenes = scene_breakdown["scenes"]
    mission_id = st.session_state.get("mission_id", "unknown_mission")
    mission_title = st.session_state.get("mission_title", "Untitled Mission")

    progress = get_mission_progress(mission_id)

    col_h1, col_h2, col_h3 = st.columns([2, 1, 1])
    with col_h1:
        st.subheader(f"📝 {mission_title}")
    with col_h2:
        st.metric("Progress", f"{progress['written_clips']}/{progress['total_clips']} clips")
    with col_h3:
        if st.button("💾 Save Progress", use_container_width=True):
            mission_data = {
                "mission_id": mission_id,
                "mission_title": mission_title,
                "learning_language": st.session_state.get("learning_language", "en"),
                "cefr_range_start": st.session_state.get("cefr_start", "A1"),
                "cefr_range_end": st.session_state.get("cefr_end", "A2"),
                "story_text": st.session_state.get("mission_story", ""),
                "scene_breakdown": scene_breakdown,
                "progress": progress,
                "last_saved": datetime.now().isoformat(),
                "created_date": st.session_state.get("created_date", datetime.now().isoformat())
            }
            if save_mission_json(mission_id, mission_data):
                st.success("✅ Progress saved!")
                st.rerun()

    st.progress(progress['completion_pct'] / 100, text=f"{progress['completion_pct']:.1f}% Complete")
    st.markdown("---")

    scene_idx = st.selectbox(
        "Select Scene",
        range(len(scenes)),
        format_func=lambda i: f"Scene {i+1}: {scenes[i]['title']} ({sum(1 for c in load_clip_files() if c.get('scene_id') == scenes[i]['scene_id'])}/9 clips)",
        key="scene_selector"
    )

    scene = scenes[scene_idx]
    
    col_sidebar, col_main = st.columns([1, 3])

    all_clips = load_clip_files()
    scene_clips = {c.get("clip_position"): c for c in all_clips if c.get("scene_id") == scene["scene_id"]}
    
    clip_types = ["A1", "A2", "A3", "F1", "F2", "F3", "R1", "R2", "S"]

    with col_sidebar:
        st.subheader("📋 Clips")
        
        if "selected_clip_type" not in st.session_state:
            st.session_state["selected_clip_type"] = "A1"
        
        for ct in clip_types:
            is_saved = ct in scene_clips
            status = "✅" if is_saved else "⚪"
            
            if ct == st.session_state.get("selected_clip_type"):
                button_type = "primary"
            else:
                button_type = "secondary"
            
            if st.button(f"{status} {ct}", use_container_width=True, key=f"clip_btn_{ct}", type=button_type):
                st.session_state["selected_clip_type"] = ct
                st.rerun()
        
        st.caption("**Legend:**")
        st.caption("A1-A3: Teaching clips")
        st.caption("F1-F3: Fail attempts")
        st.caption("R1-R2: Retry clips")
        st.caption("S: Success clip")

    with col_main:
        clip_type = st.session_state.get("selected_clip_type", "A1")
        clip_id = f"{scene['scene_id']}_{clip_type}"
        existing_clip = scene_clips.get(clip_type)
        
        st.subheader(f"✏️ Editing: {scene['scene_id']}_{clip_type}")
        
        target_word = None
        if clip_type in ["A1", "A2", "A3"]:
            word_idx = int(clip_type[1]) - 1
            if word_idx < len(scene.get("suggested_vocabulary", [])):
                vocab_item = scene["suggested_vocabulary"][word_idx]
                target_word = vocab_item["text"]
                st.info(f"**Teaching Word:** {target_word} ({vocab_item.get('level', 'N/A')})")
        
        if existing_clip:
            st.success(f"💾 Last saved: {existing_clip.get('last_modified', 'Unknown')}")
        else:
            st.warning("⚠️ This clip has not been saved yet")
        
        col_desc_label, col_ai_btn = st.columns([3, 1])
        with col_desc_label:
            st.write("**Visual Description (motion only, no dialog)**")
        with col_ai_btn:
            if st.button("✨ AI Suggest", key=f"ai_suggest_{clip_id}", use_container_width=True):
                scene_context = st.session_state.get("current_mission", {}).get("story", "A traveler arrives in 1612 Kyoto")
                target_phrases = existing_clip.get("target_phrases", []) if existing_clip else []
                current_director_style = existing_clip.get("director_style", "cinematic_theatrical_1612") if existing_clip else "cinematic_theatrical_1612"
                
                with st.spinner("🤖 Generating AI suggestion..."):
                    try:
                        result = get_ai_clip_suggestion(scene_context, clip_id, target_phrases, current_director_style)
                        
                        if "suggestion" in result:
                            # Ensure proper encoding
                            suggestion_text = result["suggestion"]
                            # Remove any problematic unicode characters
                            suggestion_text = suggestion_text.encode('ascii', 'ignore').decode('ascii')
                            st.session_state[f"ai_suggestion_{clip_id}"] = suggestion_text
                            st.success("✅ AI suggestion generated!")
                        else:
                            error_msg = str(result.get('error', 'Unknown error'))
                            st.error(f"❌ {error_msg}")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        
        # Show AI suggestion if available
        if f"ai_suggestion_{clip_id}" in st.session_state:
            st.info(f"💡 AI Suggestion: {st.session_state[f'ai_suggestion_{clip_id}']}")
            if st.button("Use this suggestion", key=f"use_ai_{clip_id}"):
                existing_clip["visual_description"] = st.session_state[f"ai_suggestion_{clip_id}"]
        
        visual_description = st.text_area(
            "",  # Label is now above
            label_visibility="collapsed",
            value=existing_clip.get("visual_description", "") if existing_clip else "",
            height=200,
            placeholder="Describe what happens visually in this 2-4 second clip...",
            key=f"visual_desc_{clip_id}"
        )
        
        motion_emphasis = st.text_input(
            "Motion Emphasis",
            value=existing_clip.get("motion_emphasis", "") if existing_clip else "",
            placeholder="e.g., 'Steady forward walking, feet alternating'",
            key=f"motion_emph_{clip_id}"
        )
        
        col_tech1, col_tech2 = st.columns(2)
        with col_tech1:
            duration_sec = st.slider(
                "Duration (seconds)", 
                2, 4, 
                value=existing_clip.get("technical", {}).get("duration_sec", 3) if existing_clip else 3,
                key=f"duration_{clip_id}"
            )
        with col_tech2:
            resolution = st.selectbox(
                "Resolution", 
                ["720p", "1080p"], 
                index=0,
                key=f"resolution_{clip_id}"
            )
        
        if st.button("💾 Save Clip", use_container_width=True, type="primary", key=f"save_{clip_id}"):
            if not visual_description.strip():
                st.error("⚠️ Visual description is required.")
            else:
                clip_data = {
                    "clip_id": clip_id,
                    "clip_type": "flash",
                    "mission_id": mission_id,
                    "scene_id": scene["scene_id"],
                    "scene_number": scene["scene_number"],
                    "clip_position": clip_type,
                    "visual_description": visual_description,
                    "motion_emphasis": motion_emphasis,
                    "target_phrases": [target_word] if target_word else [],
                    "cefr_items": resolve_cefr_items_for_phrases(
                        st.session_state.get("learning_language", "en"),
                        [target_word] if target_word else []
                    ),
                    "technical": {
                        "duration_sec": duration_sec,
                        "width": 1280 if resolution == "720p" else 1920,
                        "height": 720 if resolution == "720p" else 1080,
                        "frame_rate": 60
                    },
                    "render": {"engine_key": DEFAULT_ENGINE_KEY},
                    "rendered": False,
                    "render_job_id": None,
                    "output_path": None,
                    "last_modified": datetime.now().isoformat()
                }
                
                if save_clip_json(clip_data):
                    if clip_data["target_phrases"]:
                        mark_cefr_items_taught(
                            st.session_state.get("learning_language", "en"),
                            clip_data["target_phrases"]
                        )
                    st.success(f"✅ Clip saved: {clip_id}")
                    st.rerun()

def clip_builder_tab():
    # RunPod Endpoint Selector
    with st.sidebar:
        st.subheader("🌐 RunPod Endpoint")
        runpod_endpoints = {
            "Yoda": "hsff3o7135wk1d-8188.proxy.runpod.net",
            "Custom": "custom"
        }
        selected_endpoint_name = st.selectbox("Endpoint", list(runpod_endpoints.keys()))
        if selected_endpoint_name == "Custom":
            custom_endpoint = st.text_input("Custom URL", placeholder="xxxxx.runpod.net")
            st.session_state["runpod_endpoint"] = custom_endpoint
        else:
            st.session_state["runpod_endpoint"] = runpod_endpoints[selected_endpoint_name]
        st.caption(f"Using: {st.session_state.get('runpod_endpoint', 'None')}")
    

    st.header("🎞️ Clip Builder")
    
    clip_files = load_clip_files()
    clip_files = [c for c in clip_files if c.get("clip_id")]
    
    if not clip_files:
        st.warning("⚠️ No clips saved yet. Please go to Scene Builder first.")
        return
    
    st.success(f"✅ Found {len(clip_files)} clip(s)")
    
    clip_ids = [c["clip_id"] for c in clip_files]
    selected_clip_id = st.selectbox("Select Clip", clip_ids)
    clip = next(c for c in clip_files if c["clip_id"] == selected_clip_id)
    
    st.markdown("---")
    st.subheader(f"Clip: {clip['clip_id']}")
    
    col_info1, col_info2 = st.columns(2)
    with col_info1:
        st.write(f"**Scene:** {clip.get('scene_id', 'N/A')}")
        st.write(f"**Position:** {clip.get('clip_position', 'N/A')}")
        st.write(f"**Duration:** {clip.get('technical', {}).get('duration_sec', 3)} seconds")
    with col_info2:
        target_phrases = clip.get('target_phrases', [])
        if target_phrases:
            st.write(f"**Target Words:** {', '.join(target_phrases)}")
        st.write(f"**Rendered:** {'✅ Yes' if clip.get('rendered') else '❌ No'}")
    
    with st.expander("📝 Visual Description"):
        st.write(clip.get('visual_description', 'N/A'))
    
    st.markdown("---")
    st.subheader("⚙️ Render Settings")
    
    col_engine, col_tech = st.columns(2)
    
    col_engine, col_director = st.columns(2)
    
    with col_engine:
        engine_options = list(ENGINE_REGISTRY.keys())
        engine_labels = [ENGINE_REGISTRY[k]["label"] for k in engine_options]
        selected_engine_idx = st.selectbox("WAN 2.2 Engine", range(len(engine_options)), format_func=lambda i: engine_labels[i], key="clip_builder_engine")
        engine_key = engine_options[selected_engine_idx]
        engine_cfg = ENGINE_REGISTRY[engine_key]
        st.caption(engine_cfg["notes"])
    
    with col_director:
        director_styles = load_director_styles()
        if director_styles:
            style_options = list(director_styles.keys())
            style_labels = [director_styles[k]["name"] for k in style_options]
            
            # Get current style or default
            current_style = clip.get("director_style", "cinematic_theatrical_1612")
            try:
                default_idx = style_options.index(current_style)
            except ValueError:
                default_idx = 0
            
            selected_style_idx = st.selectbox(
                "🎬 Director Style",
                range(len(style_options)),
                format_func=lambda i: style_labels[i],
                index=default_idx,
                key="clip_builder_director_style"
            )
            
            director_style = style_options[selected_style_idx]
            style_info = director_styles[director_style]
            st.caption(f"📝 {style_info['description']}")
            
            # Auto-suggest engine based on style
            recommended = style_info.get("recommended_engine")
            if recommended and recommended != engine_key:
                st.info(f"💡 Style recommends: {ENGINE_REGISTRY[recommended]['label']}")
        else:
            director_style = "cinematic_theatrical_1612"
    
    with col_tech:
        resolution = st.selectbox("Resolution", ["720p", "1080p"], index=0, key="clip_builder_resolution")
        fps = st.selectbox("FPS", [16, 24, 30, 60], index=3)
    
    # Ensure clip has required keys (THIS IS THE FIX)
    if "render" not in clip:
        clip["render"] = {}
    if "technical" not in clip:
        clip["technical"] = {}
    
    clip["render"]["engine_key"] = engine_key
    clip["director_style"] = director_style
    clip["technical"]["frame_rate"] = fps
    if resolution == "720p":
        clip["technical"]["width"] = 1280
        clip["technical"]["height"] = 720
    else:
        clip["technical"]["width"] = 1920
        clip["technical"]["height"] = 1080
    
    st.markdown("---")
    col_video, col_still = st.columns(2)
    
    with col_video:
        if st.button("🎬 Generate Video", use_container_width=True, type="primary"):
            is_valid, msg = validate_clip_data(clip)
            if not is_valid:
                st.error(f"⚠️ Validation failed: {msg}")
            else:
                with st.spinner(f"🚀 Sending clip to {engine_cfg['label']}..."):
                    result = render_clip_via_engine(clip)
                if result.get("status") == "success":
                    st.success(f"✅ Video job submitted via {engine_cfg['label']}")
                    if result.get("prompt_id"):
                        st.info(f"Prompt ID: {result['prompt_id']}")
                    if result.get("stdout"):
                        with st.expander("Pipeline output"):
                            st.code(result["stdout"])
                else:
                    st.error(f"❌ Error: {result.get('error')}")
                    if result.get("stdout"):
                        with st.expander("Pipeline output"):
                            st.code(result["stdout"])
    
    with col_still:
        if st.button("🖼️ Generate Still", use_container_width=True):
            if not clip.get("visual_description", "").strip():
                st.error("⚠️ Visual description required.")
            else:
                still_clip = dict(clip)
                still_clip["render"]["engine_key"] = "wan22_t2i_image"
                with st.spinner("🎨 Sending still-image job to Wan 2.2 T2I..."):
                    result = render_clip_via_engine(still_clip)
                if result.get("status") == "success":
                    st.success("✅ Image job submitted via Wan 2.2 Text-to-Image")
                    if result.get("prompt_id"):
                        st.info(f"Prompt ID: {result['prompt_id']}")
                    if result.get("stdout"):
                        with st.expander("Pipeline output"):
                            st.code(result["stdout"])
                else:
                    st.error(f"❌ Error: {result.get('error')}")
                    if result.get("stdout"):
                        with st.expander("Pipeline output"):
                            st.code(result["stdout"])
    
    st.markdown("---")
    st.subheader("📥 Check Render Status")
    st.caption("Poll for completed renders and download them")
    
    col_prompt, col_check = st.columns([3, 1])
    
    with col_prompt:
        prompt_id_input = st.text_input(
            "Prompt ID",
            placeholder="Enter prompt_id from render job...",
            key="status_check_prompt_id"
        )
    
    with col_check:
        st.write("")  # Spacer
        st.write("")  # Spacer
        check_button = st.button("🔍 Check Status", use_container_width=True, type="primary")
    
    if check_button and prompt_id_input:
        endpoint = st.session_state.get("runpod_endpoint", "hsff3o7135wk1d-8188.proxy.runpod.net")
        
        with st.spinner(f"Checking status for {prompt_id_input[:8]}..."):
            import subprocess
            result = subprocess.run(
                ["python3", "/root/time-trek-video-pipeline/poll_and_download.py", prompt_id_input, endpoint],
                capture_output=True,
                text=True,
                timeout=300
            )
            
            try:
                poll_data = json.loads(result.stdout)
                
                if poll_data["status"] == "success":
                    files = poll_data.get("downloaded_files", [])
                    render_time = poll_data.get("render_time_sec", 0)
                    
                    st.success(f"✅ Downloaded {len(files)} file(s) in {render_time}s!")
                    
                    for file_info in files:
                        st.write(f"📁 {file_info['filename']}")
                    
                    st.info("Go to the 'Rendered Videos' tab to view!")
                
                elif poll_data["status"] == "timeout":
                    st.warning("⏳ Job is still rendering. Try again in a few minutes.")
                
                else:
                    st.error(f"❌ {poll_data.get('error', 'Unknown error')}")
            
            except Exception as e:
                st.error(f"Error: {e}")
                if result.stderr:
                    with st.expander("Details"):
                        st.code(result.stderr)
    
    st.markdown("---")
    st.subheader("🎬 Batch Render")
    st.info("Batch rendering will be implemented in a future update.")

# ============================================================
# MAIN APP
# ============================================================

def main():
    st.set_page_config(
        page_title="TimeTrek Scripting Tool",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🎬 TimeTrek Scripting Tool")
    st.caption("WAN 2.2 Only - Flash Video Mission Creator")
    
    if "active_tab" not in st.session_state:
        st.session_state["active_tab"] = 0
    
    tab_names = ["📖 Mission Planner", "🎬 Scene Builder", "🎞️ Clip Builder", "🎨 Storyboard", "📥 Rendered Videos", "📝 Edit & Commit"]
    tabs = st.tabs(tab_names)
    
    with tabs[0]:
        mission_planner_tab()
    with tabs[1]:
        scene_builder_tab()
    with tabs[2]:
        clip_builder_tab()
    with tabs[3]:
        st.header("🎨 Storyboard")
        st.info("Storyboard feature coming soon!")
    with tabs[4]:
        rendered_videos_tab()
    with tabs[5]:
        st.header("📝 Edit & Commit")
        st.info("Batch editing and version control will be implemented in a future update.")


if __name__ == "__main__":
    main()
