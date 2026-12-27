# Deployment patch
Merge these files into the existing student-risk-xai repository, replacing app.py and src/explainer.py. Keep all other original src modules. Use Python 3.11.

Local: `python -m pip install -r requirements.txt` then `python -m streamlit run app.py`.

Cloud: visit https://share.streamlit.io/ and create an app from waznahHMS/student-risk-xai, branch main, entrypoint app.py. Select Python 3.11 in advanced settings. The app attempts to retrieve the official UCI dataset if missing. If blocked, download the Student Performance archive from https://archive.ics.uci.edu/dataset/320/student+performance and commit student-por.csv under data/.

GitHub Pages cannot execute Python. After Streamlit deployment, add the actual Streamlit URL to your README or Pages landing page. No live URL is assumed here.

This patch uses the existing trained-at-startup models, corrects global SHAP aggregation and supports modern SHAP output. It replaces shared disk logging with session-only logging and uses a composite fictional baseline. The what-if planner tests changes to study time and absences, without claiming causal impact. No real student data should be entered. Dependencies and end-to-end runtime have not been tested in this environment.
