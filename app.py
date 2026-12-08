"""따릉이 대여 수준 예측 앱 (Streamlit)

명세 네 칸
- 입력: 화면에서 고른 요일, 대여소 유형, 거치대 수, 기온, 강수량, 풍속
- 출력: 「많음」/「적음」 예측, 「많음」 확률, 한계 안내문
- 하면 안 되는 일: raw/ 원본을 읽지 않는다(배포한 앱에는 원본이 없다). 있을 수 없는 값으로 예측하지 않는다
- 실패 시 동작: results/model.joblib이 없으면 이유를 보여 주고 멈춘다. 있을 수 없는 값은 거절,
              배운 범위 밖의 값은 경고를 띄운 뒤 예측한다
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "results" / "model.joblib"

# README 6절과 같은 내용
LIMITS = [
    "서울시 실제 기록이 아니라 규칙을 정해 만든 가상 데이터로 배운 모델이라, 실제 따릉이 대여량을 예측한 결과가 아니다.",
    "앱에 넣은 모델(결정트리, 깊이 3)은 기온과 강수량만 보고 판단한다. 요일, 대여소 유형, 거치대 수를 바꿔도 예측이 달라지지 않는다.",
    "테스트 133줄 중 22줄을 틀렸다(테스트 정확도 0.835). 특히 기온 17~27도·비가 적은 날은 실제로는 「적음」인데 「많음」으로 예측한 경우가 많았다.",
    "훈련 데이터는 3월~11월 기록뿐이고, 배운 범위 밖의 값(예: 기온 36.4도 초과)에서는 예측의 근거가 없다.",
]

# 현실에서 있을 수 없는 값 (이 범위를 벗어나면 예측하지 않는다)
POSSIBLE = {"거치대수": (1, 200), "기온": (-40.0, 50.0), "강수량": (0.0, 500.0), "풍속": (0.0, 60.0)}
UNITS = {"거치대수": "대", "기온": "도", "강수량": "mm", "풍속": "m/s"}

st.set_page_config(page_title="따릉이 대여 수준 예측", page_icon="🚲")
st.title("🚲 따릉이 대여 수준 예측")
st.caption("대여소의 하루 조건을 넣으면 그날 대여가 「많음」인지 「적음」인지 분류한다.")

if not MODEL_PATH.exists():
    st.error("results/model.joblib이 없습니다. train.py를 먼저 실행해 모델을 저장해야 앱이 동작합니다.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model, ranges, cats = bundle["model"], bundle["ranges"], bundle["categories"]

st.subheader("입력")
c1, c2 = st.columns(2)
with c1:
    weekday = st.selectbox("요일", ["월", "화", "수", "목", "금", "토", "일"])
    station = st.selectbox("대여소 유형", cats["대여소유형"])
    racks = st.number_input("거치대 수 (대)", value=20, step=1)
with c2:
    temp = st.number_input("기온 (도)", value=20.0, step=0.5, format="%.1f")
    rain = st.number_input("강수량 (mm)", value=0.0, step=0.5, format="%.1f")
    wind = st.number_input("풍속 (m/s)", value=2.0, step=0.5, format="%.1f")

values = {"거치대수": racks, "기온": temp, "강수량": rain, "풍속": wind}

impossible = [f"{k} {v:g}{UNITS[k]} (가능한 범위 {lo:g}~{hi:g})"
              for k, v in values.items() for lo, hi in [POSSIBLE[k]] if not lo <= v <= hi]
outside = [f"{k} {v:g}{UNITS[k]} (훈련 데이터 범위 {lo:g}~{hi:g})"
           for k, v in values.items() for lo, hi in [ranges[k]] if not lo <= v <= hi]

st.subheader("예측 결과")
if impossible:
    st.error("있을 수 없는 값이 있어 예측하지 않았습니다: " + ", ".join(impossible))
else:
    if outside:
        st.warning("배운 범위 밖의 값이 있습니다. 아래 예측은 근거가 약합니다: " + ", ".join(outside))
    row = pd.DataFrame([{"요일": weekday, "대여소유형": station, **values}])
    label = model.predict(row)[0]
    p_many = model.predict_proba(row)[0][list(model.classes_).index("많음")]
    st.metric("예측", f"대여 {label}", help=f"모델: {bundle['name']}")
    st.write(f"「많음」일 확률: **{p_many:.0%}** (같은 조건의 훈련 데이터 중 「많음」이었던 비율)")

st.subheader("이 앱의 한계")
for item in LIMITS:
    st.markdown(f"- {item}")
st.caption(f"모델: {bundle['name']} · 테스트 정확도 {bundle['test_accuracy']:.3f}")
