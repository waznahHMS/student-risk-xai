import io
import zipfile
from urllib.request import urlopen
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, roc_auc_score
from src.config import DATA_PATH
from src.data_prep import load_and_prep_data, get_feature_names
from src.model import train_models
from src.explainer import get_shap_values, get_human_readable_explanation
from src.trust_score import compute_trust_score
from src.pdf_report import build_pdf_report

st.set_page_config(page_title='The Confidence Ledger', layout='wide')
@st.cache_resource
def initialize():
    if not DATA_PATH.exists():
        with urlopen('https://archive.ics.uci.edu/static/public/320/student+performance.zip', timeout=30) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        if 'student-por.csv' not in archive.namelist():
            archive = zipfile.ZipFile(io.BytesIO(archive.read('student.zip')))
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        DATA_PATH.write_bytes(archive.read('student-por.csv'))
    train,test,yt,yv,pre = load_and_prep_data()
    rf,lr = train_models(train,yt,pre)
    names = get_feature_names(rf.named_steps['preprocessor'],train)
    _,sv,_,_ = get_shap_values(rf,train,test)
    importance = pd.DataFrame({'feature':names,'importance':np.abs(sv[1]).mean(axis=0)}).sort_values('importance',ascending=False)
    return train,test,yv,rf,lr,names,importance

st.title('The Confidence Ledger')
st.caption('Explainable AI · Student learning risk · Research demonstration')
st.warning('Use fictional profiles only. Do not use for admissions, grading, discipline or individual educational decisions. Historical Portuguese data may not generalize.')
try:
    train,test,y,rf,lr,names,importance = initialize()
except Exception as e:
    st.error(f'Initialization failed: {e}. Place the official student-por.csv in data/ and restart.')
    st.stop()
# Construct a composite fictional baseline, not a real student's record.
base = {c: train[c].mode().iloc[0] for c in train.columns}
with st.sidebar:
    st.header('Fictional profile')
    inputs = {}
    for c in train.columns:
        if pd.api.types.is_numeric_dtype(train[c]):
            lo,hi = int(train[c].min()),int(train[c].max())
            inputs[c] = st.slider(c,lo,hi,int(base[c])) if lo<hi else lo
        else:
            opts = sorted(train[c].unique().tolist())
            inputs[c] = st.selectbox(c,opts,index=opts.index(base[c]))
inst = pd.DataFrame([inputs],columns=train.columns)
p,q = float(rf.predict_proba(inst)[0,1]),float(lr.predict_proba(inst)[0,1])
pred = int(p>=.5); agree = pred == int(q>=.5); conf = max(p,1-p)
_,sv,_,_ = get_shap_values(rf,train,inst)
trust = compute_trust_score(conf,agree,sv[1][0])
explanations = get_human_readable_explanation(sv,names)
cols=st.columns(4)
for col,label,value in zip(cols,['Modeled risk','RF probability','LR probability','Heuristic trust'],['Elevated' if pred else 'Lower',f'{p:.1%}',f'{q:.1%}',f'{trust}/100']): col.metric(label,value)
st.caption('Models agree' if agree else 'Models disagree. Interpret with caution.')
a,b,c,d=st.tabs(['Explanation','What-if planner','Model transparency','Audit & export'])
with a:
    st.subheader('Local feature contributions')
    local=pd.DataFrame({'feature':names,'SHAP contribution':sv[1][0]})
    local=local.loc[local['SHAP contribution'].abs().nlargest(12).index]
    st.bar_chart(local.set_index('feature'))
    for e in explanations: st.write(e)
    st.caption('Contributions describe model behavior, not causes.')
with b:
    st.subheader('Hypothetical changes')
    candidates=[]
    for feature,values in [('studytime',range(int(inputs['studytime'])+1,5)),('absences',range(0,int(inputs['absences'])))]:
        for value in values:
            trial=inst.copy();trial[feature]=value
            probability=float(rf.predict_proba(trial)[0,1])
            if probability<p: candidates.append((feature,value,probability))
    candidates.sort(key=lambda v:v[2])
    cf=None
    if candidates:
        st.dataframe(pd.DataFrame(candidates[:10],columns=['Feature','Hypothetical value','Modeled probability']),hide_index=True)
        f,v,r=candidates[0];cf=f'Changing {f} to {v} changes modeled probability to {r:.1%}. This is not a causal intervention.'
    else: st.info('No tested change lowered modeled risk.')
with c:
    st.subheader('Held-out test metrics')
    st.dataframe(pd.DataFrame([{'Model':n,'Accuracy':accuracy_score(y,m.predict(test)),'ROC-AUC':roc_auc_score(y,m.predict_proba(test)[:,1])} for n,m in [('Random Forest',rf),('Logistic Regression',lr)]]),hide_index=True)
    st.subheader('Global importance across held-out records')
    st.bar_chart(importance.head(12).set_index('feature'))
    st.caption('Trust is a heuristic combining confidence, agreement and explanation concentration. It is not calibrated reliability.')
with d:
    st.caption('Audit entries stay in this browser session and are not shared across visitors.')
    if 'ledger' not in st.session_state: st.session_state.ledger=[]
    if st.button('Record fictional scenario'):
        st.session_state.ledger.append({'RF probability':p,'LR probability':q,'trust':trust,'timestamp':pd.Timestamp.now(tz='UTC').isoformat()})
    st.dataframe(pd.DataFrame(st.session_state.ledger))
    st.download_button('Download audit CSV',pd.DataFrame(st.session_state.ledger).to_csv(index=False),'audit.csv','text/csv')
    if st.button('Clear session audit'): st.session_state.ledger=[];st.rerun()
    try:
        pdf=build_pdf_report(inputs,pred,conf,trust,'Heuristic',explanations,cf,importance)
        st.download_button('Download PDF report',pdf,'fictional-risk-report.pdf','application/pdf')
    except Exception as e: st.warning(f'PDF unavailable: {e}')
st.caption('Dataset: UCI Student Performance · Cortez & Silva (2008) · Waznah binti Haji Mohd Sallehin')
