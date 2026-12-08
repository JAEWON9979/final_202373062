"""원본 raw/따릉이_B.csv를 읽어 고친 데이터를 data/clean.csv로 저장한다.

명세 네 칸
- 입력: raw/따릉이_B.csv (받은 원본, 고치지 않는다)
- 출력: data/clean.csv, results/clean_log.txt (단계별로 몇 줄을 어떻게 고쳤는지)
- 하면 안 되는 일: 원본 파일을 고치거나 지우지 않는다. 개인정보 열과 정답을 알려 주는 열을 남기지 않는다
- 실패 시 동작: 원본이 없거나 열이 빠져 있으면 이유를 출력하고 종료 코드 1로 끝낸다
"""

import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw" / "따릉이_B.csv"
OUT = BASE / "data" / "clean.csv"
LOG = BASE / "results" / "clean_log.txt"

NEED_COLS = ["날짜", "요일", "대여소번호", "대여소유형", "거치대수", "기온",
             "강수량", "풍속", "담당자연락처", "대여건수", "대여수준"]
KEEP_COLS = ["요일", "대여소유형", "거치대수", "기온", "강수량", "풍속", "대여수준"]
WEEKDAY = {"Mon": "월", "Tue": "화", "Wed": "수", "Thu": "목",
           "Fri": "금", "Sat": "토", "Sun": "일"}
WEEKDAY_NUM = {"월": 0, "화": 1, "수": 2, "목": 3, "금": 4, "토": 5, "일": 6}

# 라벨 모순으로 볼 기준: 경계(약 36건) 근처는 건드리지 않고 명백한 것만 지운다
MANY_BUT_FEW = 10    # 「많음」인데 대여건수가 이 값 이하
FEW_BUT_MANY = 60    # 「적음」인데 대여건수가 이 값 이상

lines = []


def say(msg=""):
    print(msg)
    lines.append(str(msg))


def main():
    if not RAW.exists():
        print(f"[중단] 원본이 없습니다: {RAW}\n받은 따릉이_B.csv를 raw/ 폴더에 넣고 다시 실행하세요.")
        sys.exit(1)

    df = pd.read_csv(RAW, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in NEED_COLS if c not in df.columns]
    if missing:
        print(f"[중단] 원본에 필요한 열이 없습니다: {missing}")
        sys.exit(1)

    df = df.apply(lambda s: s.str.strip())
    say(f"원본: {len(df)}줄, 열 {len(df.columns)}개")
    say()

    # 1. 요일 표기 통일 (월요일 / Mon → 월)
    before = df["요일"].copy()
    df["요일"] = df["요일"].replace(WEEKDAY).str.replace("요일", "", regex=False)
    say(f"[1] 요일 표기 통일: {(before != df['요일']).sum()}줄 (예: 월요일, Mon → 월)")
    date_wd = pd.to_datetime(df["날짜"]).dt.weekday
    say(f"    확인: 날짜로 계산한 요일과 다른 줄 {(df['요일'].map(WEEKDAY_NUM) != date_wd).sum()}개")

    # 2. 기온의 단위 글자 제거 (28.0도 → 28.0)
    has_unit = df["기온"].str.endswith("도")
    df["기온"] = df["기온"].str.replace("도", "", regex=False)
    say(f"[2] 기온 단위 글자 '도' 제거: {has_unit.sum()}줄")

    # 3. 거치대수 음수 → 부호 오류로 보고 절댓값
    rack = pd.to_numeric(df["거치대수"])
    neg = rack < 0
    df["거치대수"] = rack.abs()
    per_station = df.groupby("대여소번호")["거치대수"].nunique()
    say(f"[3] 거치대수 음수 → 절댓값: {neg.sum()}줄 "
        f"(고친 뒤 대여소마다 거치대수가 하나뿐인지 확인: 여러 개인 대여소 {(per_station > 1).sum()}곳)")

    # 숫자 열 변환 (빈칸은 NaN이 된다)
    for c in ["기온", "강수량", "풍속", "대여건수"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 4. 완전히 같은 줄 삭제 (표기를 통일한 뒤에 비교한다)
    n = len(df)
    df = df.drop_duplicates()
    say(f"[4] 완전히 같은 줄 삭제: {n - len(df)}줄")

    # 5. 같은 날짜·같은 대여소인데 내용이 다른 줄 → 어느 쪽이 맞는지 알 수 없어 모두 삭제
    key_dup = df.duplicated(["날짜", "대여소번호"], keep=False)
    say(f"[5] 같은 날짜·같은 대여소가 두 줄 이상(내용이 다름): {key_dup.sum()}줄 삭제 "
        f"({df[key_dup].groupby(['날짜', '대여소번호']).ngroups}쌍)")
    df = df[~key_dup]

    # 6. 기온 -99 (결측 표시 코드) → 삭제
    t99 = df["기온"] == -99
    say(f"[6] 기온 -99(결측 표시 코드) 삭제: {t99.sum()}줄")
    df = df[~t99]

    # 7. 강수량 빈칸 → 삭제
    r_na = df["강수량"].isna()
    say(f"[7] 강수량 빈칸 삭제: {r_na.sum()}줄")
    df = df[~r_na]

    # 8. 라벨 모순 (대여건수와 대여수준이 정반대) → 삭제
    q = df.groupby("대여수준")["대여건수"].quantile([0.1, 0.5, 0.9]).unstack()
    say("    참고: 라벨별 대여건수 (10% / 중앙값 / 90%) "
        + ", ".join(f"{k} {r[0.1]:.0f} / {r[0.5]:.0f} / {r[0.9]:.0f}" for k, r in q.iterrows()))
    bad_many = (df["대여수준"] == "많음") & (df["대여건수"] <= MANY_BUT_FEW)
    bad_few = (df["대여수준"] == "적음") & (df["대여건수"] >= FEW_BUT_MANY)
    say(f"[8] 라벨 모순 삭제: {(bad_many | bad_few).sum()}줄 "
        f"(「많음」인데 {MANY_BUT_FEW}건 이하 {bad_many.sum()}줄, "
        f"「적음」인데 {FEW_BUT_MANY}건 이상 {bad_few.sum()}줄)")
    df = df[~(bad_many | bad_few)]

    # 9·10. 입력으로 쓰면 안 되는 열 삭제
    phone = df["담당자연락처"].str.fullmatch(r"01\d-\d{3,4}-\d{4}")
    say(f"[9] 개인정보 열 삭제: 담당자연락처 (휴대폰 번호 형태 {phone.sum()}줄, "
        f"서로 다른 번호 {df['담당자연락처'].nunique()}개)")
    say("[10] 정답을 알려 주는 열 삭제: 대여건수 (대여수준은 대여건수로 정해지므로 입력에 두면 정답 유출)")
    say("     입력 조건이 아닌 열 삭제: 날짜, 대여소번호")
    df = df[KEEP_COLS].reset_index(drop=True)

    # 남은 값 점검
    assert df.notna().all().all(), "빈칸이 남아 있습니다"
    say()
    say(f"결과: {len(df)}줄, 열 {list(df.columns)}")
    say(f"대여수준: {df['대여수준'].value_counts().to_dict()}")
    say(f"요일 값: {sorted(df['요일'].unique(), key=WEEKDAY_NUM.get)}")
    say(f"대여소유형 값: {sorted(df['대여소유형'].unique())}")
    for c in ["거치대수", "기온", "강수량", "풍속"]:
        say(f"{c}: 최소 {df[c].min()}, 최대 {df[c].max()}")

    OUT.parent.mkdir(exist_ok=True)
    LOG.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n저장: {OUT.relative_to(BASE)}, {LOG.relative_to(BASE)}")


if __name__ == "__main__":
    main()
