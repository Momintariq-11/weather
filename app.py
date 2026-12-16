"""app.py - the AirAlert web app. Double-click start_airalert.command, or run: streamlit run app.py"""
import os

import streamlit as st

from dataset_page import show_dataset_page
from live_page import show_live_page

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # works from any folder

st.set_page_config(page_title="AirAlert", page_icon="web/logo.svg", layout="wide")
st.logo("web/logo.svg", size="large")
with open("web/style.css", encoding="utf-8") as file:
    st.markdown(f"<style>{file.read()}</style>", unsafe_allow_html=True)

page = st.navigation([st.Page(show_live_page, title="Live weather", default=True),
                      st.Page(show_dataset_page, title="Dataset", url_path="dataset")], position="top")
st.title("AirAlert")
page.run()
