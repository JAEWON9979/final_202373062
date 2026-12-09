"""data/clean.csv로 기준선과 모델을 비교하고, 앱에 넣을 모델을 저장한다.

명세 네 칸
- 입력: data/clean.csv (clean.py가 만든 파일)
- 출력: results/train_log.txt(화면 출력 전부), results/wrong_examples.csv(테스트에서 틀린 사례),
        results/model.joblib(앱이 읽는 모델과 배운 범위)
- 하면 안 되는 일: 테스트 데이터로 전처리를 맞추지 않는다(분할 먼저, 전처리는 make_pipeline 안에서).
                  raw/ 원본을 읽지 않는다
- 실패 시 동작: data/clean.csv가 없으면 clean.py를 먼저 실행하라고 출력하고 종료 코드 1로 끝낸다
"""

import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
TEST_SIZE = 0.25
BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "clean.csv"
RESULTS = BASE / "results"

CAT_COLS = ["요일", "대여소유형"]
NUM_COLS = ["거치대수", "기온", "강수량", "풍속"]
TARGET = "대여수준"
LABELS = ["적음", "많음"]


class Tee:
    """화면 출력을 그대로 train_log.txt에도 남긴다."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.screen = sys.stdout

    def write(self, text):
        self.screen.write(text)
        self.file.write(text)

    def flush(self):
        self.screen.flush()
        self.file.flush()


def preprocess():
    return make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        (StandardScaler(), NUM_COLS),
    )


def main():
    if not DATA.exists():
        print(f"[중단] {DATA.relative_to(BASE)}가 없습니다. 먼저 python clean.py 를 실행하세요.")
        sys.exit(1)
    RESULTS.mkdir(exist_ok=True)
    sys.stdout = Tee(RESULTS / "train_log.txt")
    warnings.showwarning = lambda msg, cat, *a, **k: print(f"[경고] {cat.__name__}: {msg}")
    # scikit-learn 1.5.2가 새 scipy(1.18)에 옛 옵션 iprint를 넘겨 나오는 경고. 결과에는 영향이 없다
    warnings.filterwarnings("ignore", message="Unknown solver options: iprint")

    df = pd.read_csv(DATA, encoding="utf-8")
    X, y = df[CAT_COLS + NUM_COLS], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)

    print(f"scikit-learn {sklearn.__version__}, random_state={SEED}, test_size={TEST_SIZE}")
    print(f"데이터 {len(df)}줄 → 훈련 {len(X_train)}줄, 테스트 {len(X_test)}줄")
    print(f"훈련 라벨 비율: {y_train.value_counts().to_dict()}")
    print(f"테스트 라벨 비율: {y_test.value_counts().to_dict()}")
    print()

    models = {
        "기준선(가장 많은 라벨)": make_pipeline(preprocess(), DummyClassifier(strategy="most_frequent")),
        "로지스틱 회귀": make_pipeline(preprocess(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "결정트리(깊이 제한 없음)": make_pipeline(preprocess(), DecisionTreeClassifier(random_state=SEED)),
        "결정트리(깊이 3)": make_pipeline(preprocess(), DecisionTreeClassifier(max_depth=3, random_state=SEED)),
        "신경망(은닉층 1개, 뉴런 16개)": make_pipeline(preprocess(), MLPClassifier(
            hidden_layer_sizes=(16,), max_iter=2000, random_state=SEED)),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        tr = accuracy_score(y_train, model.predict(X_train))
        te = accuracy_score(y_test, model.predict(X_test))
        rows.append({"모델": name, "훈련 정확도": tr, "테스트 정확도": te, "차이(훈련-테스트)": tr - te})
    table = pd.DataFrame(rows)

    print("== 정확도 비교 ==")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()

    # 앱에 넣을 모델: 기준선을 뺀 모델 중 테스트 정확도가 가장 높은 것
    # (같으면 훈련-테스트 차이가 작은 것)
    cand = table[table["모델"] != "기준선(가장 많은 라벨)"]
    best = cand.sort_values(["테스트 정확도", "차이(훈련-테스트)"], ascending=[False, True]).iloc[0]
    best_name = best["모델"]
    model = models[best_name]
    base_acc = table.loc[0, "테스트 정확도"]
    print(f"앱에 넣을 모델: {best_name} "
          f"(테스트 정확도 {best['테스트 정확도']:.3f}, 기준선 {base_acc:.3f}보다 "
          f"{best['테스트 정확도'] - base_acc:+.3f}, 훈련-테스트 차이 {best['차이(훈련-테스트)']:.3f})")
    print()

    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=LABELS)
    print(f"== 혼동행렬: {best_name}, 테스트 {len(y_test)}줄 ==")
    print(pd.DataFrame(cm, index=[f"실제 {l}" for l in LABELS],
                       columns=[f"예측 {l}" for l in LABELS]).to_string())
    print(f"실제 「많음」을 「적음」으로 틀림: {cm[1, 0]}줄 / 실제 「적음」을 「많음」으로 틀림: {cm[0, 1]}줄")
    print()

    last = model[-1]
    if isinstance(last, DecisionTreeClassifier):
        names = [n.split("__", 1)[1] for n in model[0].get_feature_names_out()]
        print(f"== {best_name}의 규칙 (숫자 열은 표준화된 값이 아니라 원래 값으로 바꿔 적음) ==")
        scaler = model[0].named_transformers_["standardscaler"]
        tree, lines = last.tree_, []

        def walk(node, depth):
            pad = "    " * depth
            if tree.children_left[node] == -1:
                counts = tree.value[node][0]
                share = counts[list(last.classes_).index("많음")] / counts.sum()
                lines.append(f"{pad}→ 예측 {last.classes_[counts.argmax()]} (이 칸 훈련 {tree.n_node_samples[node]}줄, 많음 비율 {share:.3f})")
                return
            f, thr = names[tree.feature[node]], tree.threshold[node]
            if f in NUM_COLS:
                i = NUM_COLS.index(f)
                thr = thr * scaler.scale_[i] + scaler.mean_[i]
                cond = f"{f} <= {thr:.2f}"
            else:
                cond = f"{f}가 아님"
            lines.append(f"{pad}{cond}")
            walk(tree.children_left[node], depth + 1)
            lines.append(f"{pad}{cond.replace('<=', '>') if f in NUM_COLS else f}")
            walk(tree.children_right[node], depth + 1)

        walk(0, 0)
        print("\n".join(lines))
        print()

    proba = model.predict_proba(X_test)[:, list(model.classes_).index("많음")]
    wrong = X_test.assign(실제=y_test, 예측=pred, 많음_확률=proba.round(3))
    wrong = wrong[wrong["실제"] != wrong["예측"]]
    wrong.to_csv(RESULTS / "wrong_examples.csv", encoding="utf-8-sig")
    print(f"틀린 사례 {len(wrong)}줄 → results/wrong_examples.csv (첫 열은 clean.csv의 행 번호, 0부터)")
    print(wrong.to_string())
    print()

    ranges = {c: (float(X_train[c].min()), float(X_train[c].max())) for c in NUM_COLS}
    print("== 훈련 데이터 범위 (앱이 범위 밖 경고에 쓴다) ==")
    for c, (lo, hi) in ranges.items():
        print(f"{c}: {lo} ~ {hi}")
    joblib.dump({"model": model, "name": best_name, "ranges": ranges,
                 "test_accuracy": float(best["테스트 정확도"]),
                 "categories": {c: sorted(X_train[c].unique()) for c in CAT_COLS}},
                RESULTS / "model.joblib")
    print()
    print("저장: results/model.joblib, results/wrong_examples.csv, results/train_log.txt")


if __name__ == "__main__":
    main()
