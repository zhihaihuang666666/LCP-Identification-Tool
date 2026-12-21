1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
16
17
18
19
20
21
22
23
24
25
26
27
28
29
30
31
32
33
34
35
36
37
38
39
40
41
42
43
44
45
46
47
48
49
50
51
52
53
54
55
56
57
58
59
60
61
62
63
64
65
66
67
68
69
70
71
72
73
# 导入包
# 云端部署：选择Python 3.12，并将随附requirements.txt提交至应用目录。
# 新模型：糖尿病前期及糖尿病各8个特征；按各自模型保存的顺序输入。
# 输入完整的原始数值：对应标准化器只转换一次，再由5个RF分别预测并平均概率。
import logging
import sys
from importlib.metadata import PackageNotFoundError, version

import streamlit as st

st.set_page_config(page_title="LCP Identification Tool", layout="wide")


def ensure_compatible_environment():
    """在反序列化之前检查已验证的环境，避免旧模型被新版sklearn错误读取。"""
    expected_versions = {"scikit-learn": "1.6.1", "imbalanced-learn": "0.13.0"}
    current_versions = {}
    for package in expected_versions:
        try:
            current_versions[package] = version(package)
        except PackageNotFoundError:
            current_versions[package] = "not installed"
    current_python = sys.version_info[:2]
    if current_python != (3, 12) or current_versions != expected_versions:
        st.error("The deployment environment does not match the saved models.")
        details = [
            "Expected Python: 3.12",
            f"Current Python: {current_python[0]}.{current_python[1]}",
        ]
        for package, expected in expected_versions.items():
            details.append(f"{package}: expected {expected}; current {current_versions[package]}")
        st.code("\n".join(details), language="text")
        st.info(
            "Redeploy this app using Python 3.12 in Advanced settings and the supplied "
            "requirements.txt. Changing prediction.py alone does not change the Cloud Python version."
        )
        st.stop()


ensure_compatible_environment()

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier


## ===================== 加载模型 =====================##
# 糖尿病标准化器、模型
#model_diabetes = joblib.load("C:/Users/HZH/Desktop/MCI再修改/模型部署/rf_model_diabetes.pkl")
#model_diabetes_standardizer = joblib.load("C:/Users/HZH/Desktop/MCI再修改/模型部署/standardizer_diabetes.pkl")
# 糖尿病前期标准化器、模型
#model_prediabetes = joblib.load("C:/Users/HZH/Desktop/MCI再修改/模型部署/rf_model_prediabetes.pkl")
#model_prediabetes_standardizer = joblib.load("C:/Users/HZH/Desktop/MCI再修改/模型部署/standardizer_prediabetes.pkl")


@st.cache_resource(show_spinner=False)
def load_model_files():
    # 保留本次上传代码的4个相对路径；缓存后页面交互不重复反序列化。
    model_diabetes = joblib.load("rf_model_diabetes.pkl")
    model_diabetes_standardizer = joblib.load("standardizer_diabetes.pkl")
    model_prediabetes = joblib.load("rf_model_prediabetes.pkl")
    model_prediabetes_standardizer = joblib.load("standardizer_prediabetes.pkl")
    return (model_diabetes, model_diabetes_standardizer,
            model_prediabetes, model_prediabetes_standardizer)


try:
    (model_diabetes, model_diabetes_standardizer,
     model_prediabetes, model_prediabetes_standardizer) = load_model_files()
except Exception:
    logging.getLogger(__name__).exception("Loading the saved model files failed.")



