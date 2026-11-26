"""LLM From Scratch - model dashboard.

    streamlit run streamlit_app/app.py

Switch between the four stages of the project in the sidebar. Every stage can be trained or run
from here with live progress, and each run is saved under streamlit_app/runs/ so progress can be
compared over time. The notebooks in 01-03 and the scripts in 04-GPT-2_base are not modified.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from views import bigram_view, compare_view, gpt_view, home_view, micrograd_view, mlp_view, v5_view  # noqa: E402

st.set_page_config(page_title='LLM From Scratch', page_icon='🧠', layout='wide')

PAGES = {
    'Overview & progress': home_view,
    '01 · Micrograd': micrograd_view,
    '02 · makemore Bigram': bigram_view,
    '03 · MLP Character LM': mlp_view,
    '04 · GPT-2 base': gpt_view,
    '05 · MiniGPT v5': v5_view,
    'Compare all models': compare_view,
}

with st.sidebar:
    st.title('LLM From Scratch')
    st.caption('Kishore N · MCA Capstone · PES University')
    choice = st.radio('Model', list(PAGES), key='page')
    st.divider()
    st.caption('Path: autograd → bigram → MLP LM → GPT → MiniGPT v5. Each page trains or runs that model and '
               'saves its progress.')

PAGES[choice].render()
