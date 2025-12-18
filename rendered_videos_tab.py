
from pathlib import Path
import streamlit as st

def rendered_videos_tab():
    """Standalone Rendered Videos tab"""
    st.header("📥 Rendered Videos")
    st.caption("View and download your completed renders")
    
    rendered_dir = Path("/opt/timetrek/rendered_videos")
    
    if not rendered_dir.exists():
        rendered_dir.mkdir(parents=True, exist_ok=True)
    
    files = list(rendered_dir.glob("*"))
    
    if not files:
        st.info("No rendered videos yet. Generate some videos in the Clip Builder!")
        st.info("Videos will appear here automatically after rendering.")
        return
    
    files = sorted(files, key=lambda x: x.stat().st_mtime, reverse=True)
    st.success(f"✅ Found {len(files)} rendered file(s)")
    
    for file_path in files:
        if file_path.suffix in ['.mp4', '.png', '.jpg', '.jpeg']:
            st.markdown("---")
            st.subheader(f"🎬 {file_path.name}")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                if file_path.suffix == '.mp4':
                    st.video(str(file_path))
                else:
                    st.image(str(file_path), use_column_width=True)
            
            with col2:
                size_mb = file_path.stat().st_size / (1024 * 1024)
                st.write(f"**Size:** {size_mb:.2f} MB")
                
                with open(file_path, 'rb') as f:
                    mime = "video/mp4" if file_path.suffix == '.mp4' else "image/png"
                    st.download_button(
                        "📥 Download",
                        f.read(),
                        file_name=file_path.name,
                        mime=mime,
                        use_container_width=True,
                        key=f"download_{file_path.name}"
                    )
