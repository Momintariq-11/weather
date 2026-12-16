#!/bin/zsh
# Double-click this file on a Mac to open AirAlert in the browser. Close its window to stop.
cd "$(dirname "$0")"
/opt/anaconda3/bin/python -m streamlit run app.py --server.address localhost  # only this laptop can open it
