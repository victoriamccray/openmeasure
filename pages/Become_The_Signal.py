"""
Become the Signal - the interactive 3D neurosecurity experience.

Not a workflow: no catalog entry, no module_key, no lifecycle stage. Same
"reference page declared directly in Home.py" pattern as
pages/Research_Journeys.py, so it sits under Getting Started in the
sidebar.

The experience itself is a static page (experiences/become-the-signal/)
published to GitHub Pages. This page embeds that published copy and links
to it for full-screen use. Its Streamlit companion is Multimodal Signal
Convergence, which this page links to as the next step.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import streamlit.components.v1 as components

BECOME_THE_SIGNAL_URL = "https://victoriamccray.github.io/openmeasure/become-the-signal/"
COMPANION_PAGE = "pages/Multimodal_Signal_Convergence.py"
EMBED_HEIGHT_PX = 720

st.set_page_config(
    page_title="OpenMeasure - Become the Signal",
    page_icon=":material/graphic_eq:",
    layout="wide",
)

st.title("Become the Signal")
st.caption("Privacy & Neurosecurity, interactive 3D experience")

st.write(
    "Travel through a neurotechnology system as one EEG recording from a "
    "public dataset, choose safeguards, and see what each protects and "
    "leaves exposed."
)

st.link_button(
    "Open full screen",
    BECOME_THE_SIGNAL_URL,
    icon=":material/open_in_new:",
)

components.iframe(BECOME_THE_SIGNAL_URL, height=EMBED_HEIGHT_PX, scrolling=True)

st.caption(
    "The 3D view works best full screen on a laptop or desktop. The "
    "recording is from OpenNeuro ds005420 (CC0)."
)

st.divider()

st.page_link(
    COMPANION_PAGE,
    label="Next, explore the same signal step by step in Multimodal Signal Convergence",
    icon=":material/arrow_forward:",
)
