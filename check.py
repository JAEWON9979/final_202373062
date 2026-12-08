"""제출 전 점검 (교재 표 14.2의 검사 여덟 개)

명세 네 칸
- 입력: 이 폴더의 README.md, AI_LOG.md, data/clean.csv, results/, 모든 .py 파일
- 출력: 검사마다 한 줄에 PASS 또는 FAIL, 마지막 줄에 「FAIL n개」.
        파일 경로를 하나 주면(python check.py check_final.txt) 같은 내용을 그 파일에도 저장한다
- 하면 안 되는 일: 파일을 고치거나 지우지 않는다(결과 파일 저장만 한다). 파이썬 파일을 실행하지 않는다
- 실패 시 동작: 검사 하나가 오류로 멈춰도 그 검사만 FAIL로 적고 나머지 검사를 계속한다
"""

import ast
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
SKIP_DIRS = {".venv", "venv", "__pycache__", ".git", "raw"}

# 채우지 않은 자리를 뜻하는 표시
BLANK_MARKS = ["___", "TODO", "(작성)", "작성 예정", "[입력]", "[출력]", "(빈칸)", "??"]
SECRET_RE = re.compile(r"""(api[_-]?key|secret|token|password|서비스키|인증키)\s*[=:]\s*["'][^"']+["']""", re.I)
PHONE_RE = re.compile(r"01[016789]-?\d{3,4}-?\d{4}")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PRIVATE_COLS = ["이름", "성명", "학번", "연락처", "전화", "휴대폰", "주소", "이메일"]


def files(*patterns):
    for pattern in patterns:
        for p in BASE.rglob(pattern):
            if not SKIP_DIRS & set(p.relative_to(BASE).parts):
                yield p


def read(path):
    return path.read_text(encoding="utf-8")


def blanks_in(text):
    return [m for m in BLANK_MARKS if m in text]


def check_readme():
    p = BASE / "README.md"
    if not p.exists():
        return False, "README.md 없음"
    text = read(p)
    has_problem = any("넣으면" in line for line in text.splitlines())
    left = blanks_in(text)
    return has_problem and not left, f"「넣으면」 문장 {'있음' if has_problem else '없음'}, 빈칸 표시 {left or '없음'}"


def check_data():
    p = BASE / "data" / "clean.csv"
    if not p.exists():
        return False, "data/clean.csv 없음"
    n = len(read(p).splitlines()) - 1
    return n >= 100, f"data/clean.csv 데이터 {n}줄 (머리줄 제외)"


def check_syntax():
    bad, total = [], 0
    for p in files("*.py"):
        total += 1
        try:
            ast.parse(read(p), filename=str(p))
        except SyntaxError as e:
            bad.append(f"{p.relative_to(BASE)}:{e.lineno}")
    return not bad, f".py {total}개 중 문법 오류 {bad or '없음'}"


def check_evidence():
    log = BASE / "results" / "train_log.txt"
    if not log.exists():
        return False, "results/train_log.txt 없음"
    older = []
    for name in ["train.py", "clean.py", "data/clean.csv"]:
        p = BASE / name
        if not p.exists():
            older.append(f"{name} 없음")
        elif p.stat().st_mtime > log.stat().st_mtime:
            older.append(f"{name}이 로그보다 나중에 바뀜")
    return not older, "train_log.txt가 train.py, clean.py, data/clean.csv보다 나중" if not older else ", ".join(older)


def check_wrong():
    p = BASE / "results" / "wrong_examples.csv"
    return p.exists(), "results/wrong_examples.csv " + ("있음" if p.exists() else "없음")


def check_secret():
    hits = []
    for p in files("*.py", "*.md", "*.txt", "*.toml", "*.json", "*.env"):
        for i, line in enumerate(read(p).splitlines(), 1):
            if SECRET_RE.search(line):
                hits.append(f"{p.relative_to(BASE)}:{i}")
    return not hits, f"키를 직접 적은 줄 {hits or '없음'}"


def check_private():
    p = BASE / "data" / "clean.csv"
    if not p.exists():
        return False, "data/clean.csv 없음"
    df = pd.read_csv(p, dtype=str, encoding="utf-8")
    cols = [c for c in df.columns if any(w in c for w in PRIVATE_COLS)]
    text = df.to_csv(index=False)
    phones, emails = len(PHONE_RE.findall(text)), len(EMAIL_RE.findall(text))
    ok = not cols and not phones and not emails
    return ok, f"개인정보 열 {cols or '없음'}, 휴대폰 번호 {phones}개, 이메일 {emails}개"


def check_ailog():
    p = BASE / "AI_LOG.md"
    if not p.exists():
        return False, "AI_LOG.md 없음"
    left = blanks_in(read(p))
    return not left, f"빈칸 표시 {left or '없음'}"


CHECKS = [
    ("1 README", check_readme),
    ("2 데이터", check_data),
    ("3 코드 문법", check_syntax),
    ("4 실행 증거", check_evidence),
    ("5 틀린 사례", check_wrong),
    ("6 비밀키", check_secret),
    ("7 개인정보", check_private),
    ("8 AI 기록", check_ailog),
]


def main():
    out, fails = [], 0
    for name, fn in CHECKS:
        try:
            ok, why = fn()
        except Exception as e:  # 검사 하나가 멈춰도 나머지는 계속한다
            ok, why = False, f"검사 중 오류: {type(e).__name__}: {e}"
        fails += not ok
        out.append(f"{'PASS' if ok else 'FAIL'}  {name}: {why}")
    out.append(f"FAIL {fails}개")
    print("\n".join(out))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
