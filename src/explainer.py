import numpy as np
import shap

def dense(x):
    return x.toarray() if hasattr(x, 'toarray') else np.asarray(x)

def get_shap_values(model_pipeline, X_train, X_test_instance):
    pre = model_pipeline.named_steps['preprocessor']
    train = dense(pre.transform(X_train))
    test = dense(pre.transform(X_test_instance))
    explainer = shap.TreeExplainer(model_pipeline.named_steps['classifier'])
    values = explainer.shap_values(test)
    if isinstance(values, np.ndarray) and values.ndim == 3:
        values = [values[:, :, i] for i in range(values.shape[2])]
    return explainer, values, train, test

def get_human_readable_explanation(shap_values, feature_names, instance_idx=0):
    impacts = sorted(zip(feature_names, shap_values[1][instance_idx]), key=lambda x: abs(x[1]), reverse=True)
    return [f"**{name.replace('_', ' ').title()}** {'increased' if v > 0 else 'decreased' if v < 0 else 'did not change'} modeled risk." for name,v in impacts[:3]]
