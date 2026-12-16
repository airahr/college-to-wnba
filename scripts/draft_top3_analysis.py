#!/usr/bin/env python3
"""
WNBA 드래프트 1~3순위(2006-2026)를 NCAA 여자농구 데이터셋 선수와 매칭하고,
리그 대비 상대 지표(PER, PER+, 시즌 내 백분위 등)를 계산한다.

사용법:
    pip install pandas pyarrow
    python draft_top3_analysis.py "/path/to/Basketball Data Files"

출력 (현재 폴더의 out/ 아래):
    coverage_by_season.csv   시즌별 데이터 커버리지 (먼저 확인할 것)
    player_seasons.csv       전 선수 시즌별 지표 (나중에 전체 드래프티로 확장할 때 재사용)
    pick_matches.csv         드래프티 ↔ athlete_id 매칭 결과 + 매칭 방법
    picks_college.csv        드래프티별 마지막 대학 시즌 / 커리어 최고 시즌 지표

PER 계산은 Hollinger 공식(Basketball-Reference 방식)을 그대로 쓰되,
league 상수(VOP, DRB%, factor, pace)는 NCAA 여자농구 시즌별 데이터에서 직접 계산한다.
각 시즌 리그 평균 PER = 15 로 정규화되므로 PER+ = PER / 15 * 100 이 wRC+ 같은 역할을 한다.
"""
import re
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. 드래프트 1~3순위 (출처: Wikipedia "YYYY WNBA draft" 페이지)
#    college=None 이면 NCAA 출신이 아님 → 매칭 대상에서 제외
# ---------------------------------------------------------------------------
DRAFT = [
    (2006, 1, "Seimone Augustus", "LSU"),
    (2006, 2, "Cappie Pondexter", "Rutgers"),
    (2006, 3, "Monique Currie", "Duke"),
    (2007, 1, "Lindsey Harding", "Duke"),
    (2007, 2, "Jessica Davenport", "Ohio State"),
    (2007, 3, "Armintie Price", "Ole Miss"),
    (2008, 1, "Candace Parker", "Tennessee"),
    (2008, 2, "Sylvia Fowles", "LSU"),
    (2008, 3, "Candice Wiggins", "Stanford"),
    (2009, 1, "Angel McCoughtry", "Louisville"),
    (2009, 2, "Marissa Coleman", "Maryland"),
    (2009, 3, "Kristi Toliver", "Maryland"),
    (2010, 1, "Tina Charles", "UConn"),
    (2010, 2, "Monica Wright", "Virginia"),
    (2010, 3, "Kelsey Griffin", "Nebraska"),
    (2011, 1, "Maya Moore", "UConn"),
    (2011, 2, "Liz Cambage", None),            # Bulleen Boomers (Australia)
    (2011, 3, "Courtney Vandersloot", "Gonzaga"),
    (2012, 1, "Nneka Ogwumike", "Stanford"),
    (2012, 2, "Shekinna Stricklen", "Tennessee"),
    (2012, 3, "Devereaux Peters", "Notre Dame"),
    (2013, 1, "Brittney Griner", "Baylor"),
    (2013, 2, "Elena Delle Donne", "Delaware"),
    (2013, 3, "Skylar Diggins", "Notre Dame"),
    (2014, 1, "Chiney Ogwumike", "Stanford"),
    (2014, 2, "Odyssey Sims", "Baylor"),
    (2014, 3, "Kayla McBride", "Notre Dame"),
    (2015, 1, "Jewell Loyd", "Notre Dame"),
    (2015, 2, "Amanda Zahui B.", "Minnesota"),
    (2015, 3, "Kaleena Mosqueda-Lewis", "UConn"),
    (2016, 1, "Breanna Stewart", "UConn"),
    (2016, 2, "Moriah Jefferson", "UConn"),
    (2016, 3, "Morgan Tuck", "UConn"),
    (2017, 1, "Kelsey Plum", "Washington"),
    (2017, 2, "Alaina Coates", "South Carolina"),
    (2017, 3, "Evelyn Akhator", "Kentucky"),
    (2018, 1, "A'ja Wilson", "South Carolina"),
    (2018, 2, "Kelsey Mitchell", "Ohio State"),
    (2018, 3, "Diamond DeShields", "Tennessee"),  # 2017 이후 해외 리그 → 대학 마지막 시즌은 2017
    (2019, 1, "Jackie Young", "Notre Dame"),
    (2019, 2, "Asia Durr", "Louisville"),
    (2019, 3, "Teaira McCowan", "Mississippi State"),
    (2020, 1, "Sabrina Ionescu", "Oregon"),
    (2020, 2, "Satou Sabally", "Oregon"),
    (2020, 3, "Lauren Cox", "Baylor"),
    (2021, 1, "Charli Collier", "Texas"),
    (2021, 2, "Awak Kuier", None),             # Passalacqua Ragusa (Italy)
    (2021, 3, "Aari McDonald", "Arizona"),
    (2022, 1, "Rhyne Howard", "Kentucky"),
    (2022, 2, "NaLyssa Smith", "Baylor"),
    (2022, 3, "Shakira Austin", "Ole Miss"),
    (2023, 1, "Aliyah Boston", "South Carolina"),
    (2023, 2, "Diamond Miller", "Maryland"),
    (2023, 3, "Maddy Siegrist", "Villanova"),
    (2024, 1, "Caitlin Clark", "Iowa"),
    (2024, 2, "Cameron Brink", "Stanford"),
    (2024, 3, "Kamilla Cardoso", "South Carolina"),
    (2025, 1, "Paige Bueckers", "UConn"),
    (2025, 2, "Dominique Malonga", None),      # ASVEL Féminin (France)
    (2025, 3, "Sonia Citron", "Notre Dame"),
    (2026, 1, "Azzi Fudd", "UConn"),
    (2026, 2, "Olivia Miles", "TCU"),          # Notre Dame → TCU 전학. athlete_id로 두 학교 시즌 모두 잡힘
    (2026, 3, "Awa Fam", None),                # Valencia (Spain)
]

# 학교 이름 표기 차이 보정 (데이터셋 쪽 표기 후보)
SCHOOL_ALIASES = {
    "uconn": ["uconn", "connecticut"],
    "ole miss": ["ole miss", "mississippi"],
    "lsu": ["lsu", "louisiana state"],
    "mississippi state": ["mississippi state", "mississippi st", "miss state"],
    "ohio state": ["ohio state", "ohio st"],
    "tcu": ["tcu", "texas christian"],
    "unc": ["north carolina"],
    "pitt": ["pittsburgh", "pitt"],
    "tennessee at martin": ["ut martin", "tennessee martin"],
    "usc": ["usc", "southern california"],
    "ucf": ["ucf", "central florida"],
    "smu": ["smu", "southern methodist"],
    "byu": ["byu", "brigham young"],
    "vcu": ["vcu", "virginia commonwealth"],
    "fiu": ["fiu", "florida international"],
}

# 자동 매칭이 틀렸거나 실패했을 때 직접 지정: {(draft_year, pick): athlete_id}
MANUAL_OVERRIDES = {
    # (2015, 2): 1234567,
}

# 데이터셋 표기가 다른 선수: {드래프트 명단 이름: [데이터셋 표기, ...]}
NAME_ALIASES = {
    "Asia Durr": ["AD Durr"],
    "Brittany Boyd": ["Brittany Boyd-Jones"],
}

FIRST_SEASON = 2014        # 2013 이전은 시즌당 5~585경기뿐이라 사용 불가
# 백분위 계산 자격: 팀이 데이터에 잡힌 경기 시간의 40% 이상 + 8경기 이상
# (2014-16은 경기 커버리지가 1/3 수준이라 고정 분(예: 300분) 기준을 쓰면 시즌 간 불공평)
MIN_MIN_SHARE = 0.40
MIN_GAMES = 8
D1_MIN_GAMES = 20          # 2017+ 어느 시즌이든 20경기 이상 잡힌 팀 = Division I 로 간주
# 스크립트가 scripts/ 폴더 안에 있든 프로젝트 맨 위에 있든, 경로는 프로젝트 폴더 기준
_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "scripts" else _HERE
OUT = ROOT / "out"

STAT_COLS = [
    "minutes", "field_goals_made", "field_goals_attempted",
    "three_point_field_goals_made", "three_point_field_goals_attempted",
    "free_throws_made", "free_throws_attempted",
    "offensive_rebounds", "defensive_rebounds", "rebounds",
    "assists", "steals", "blocks", "turnovers", "fouls", "points",
]
SHORT = {
    "minutes": "MP", "field_goals_made": "FG", "field_goals_attempted": "FGA",
    "three_point_field_goals_made": "3P", "three_point_field_goals_attempted": "3PA",
    "free_throws_made": "FT", "free_throws_attempted": "FTA",
    "offensive_rebounds": "ORB", "defensive_rebounds": "DRB", "rebounds": "TRB",
    "assists": "AST", "steals": "STL", "blocks": "BLK", "turnovers": "TOV",
    "fouls": "PF", "points": "PTS",
}
S = list(SHORT.values())


# ---------------------------------------------------------------------------
# 로딩
# ---------------------------------------------------------------------------
def load_game_box(folder: Path) -> pd.DataFrame:
    cols = ["game_id", "season", "season_type", "athlete_id", "athlete_display_name",
            "team_id", "team_location", "team_short_display_name", "team_display_name",
            "opponent_team_id", "did_not_play"] + STAT_COLS
    pq = folder / "game_box.parquet"
    if pq.exists():
        df = pd.read_parquet(pq, columns=cols)
    else:
        df = pd.read_csv(folder / "game_box.csv", usecols=cols, low_memory=False)
    df = df.rename(columns=SHORT)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # 스탯이 비어 있거나(결측 기록) 출전 시간이 0 이하인 행은 제거
    df = df.dropna(subset=["athlete_id"] + S)
    df = df[(df["MP"] > 0) & (df["MP"] <= 60)]
    df["athlete_id"] = df["athlete_id"].astype("int64")
    # 이상치: 한 경기 FG > FGA 같은 행 제거
    df = df[(df["FG"] <= df["FGA"]) & (df["3P"] <= df["3PA"]) & (df["FT"] <= df["FTA"])]
    df = df[df["season"] >= FIRST_SEASON]

    # Division I 끼리의 경기만 사용. 2020년 이후 D-II/III/NAIA 팀(Madonna, Colby-Sawyer 등)이
    # D-I 팀과 붙은 경기에서만 등장하는데, 이들을 리그 평균에 넣으면 기준선이 낮아져
    # D-I 선수 PER이 부풀려진다.
    tg = df[df.season >= 2017].groupby(["season", "team_id"]).game_id.nunique()
    d1 = set(tg[tg >= D1_MIN_GAMES].index.get_level_values("team_id"))
    df = df[df.team_id.isin(d1) & df.opponent_team_id.isin(d1)]
    print(f"Division I 팀 {len(d1)}개 기준으로 필터링")
    return df


# ---------------------------------------------------------------------------
# 커버리지
# ---------------------------------------------------------------------------
def coverage(raw: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    a = raw.groupby("season").agg(rows=("game_id", "size"), games=("game_id", "nunique"))
    b = df.groupby("season").agg(rows_with_stats=("game_id", "size"),
                                 games_with_stats=("game_id", "nunique"),
                                 teams=("team_id", "nunique"),
                                 players=("athlete_id", "nunique"))
    c = a.join(b)
    c["stat_coverage%"] = (100 * c["rows_with_stats"] / c["rows"]).round(1)
    return c


# ---------------------------------------------------------------------------
# PER (Hollinger) — league 상수는 시즌별로 이 데이터에서 계산
# ---------------------------------------------------------------------------
def unadjusted_per(x: pd.DataFrame) -> pd.Series:
    """Hollinger uPER. x에 선수 스탯(합계) + tm_AST, tm_FG + lg_* 상수가 있어야 함.
    선수-시즌 합계든 선수-경기 한 줄이든 같은 식 (MP로 나눈 선형식이라 시즌 값 = 경기 값의 MP 가중평균)."""
    tm_ast_fg = x.tm_AST / x.tm_FG
    return (1 / x.MP) * (
        x["3P"]
        + (2 / 3) * x.AST
        + (2 - x.lg_factor * tm_ast_fg) * x.FG
        + x.FT * 0.5 * (1 + (1 - tm_ast_fg) + (2 / 3) * tm_ast_fg)
        - x.lg_VOP * x.TOV
        - x.lg_VOP * x.lg_DRBp * (x.FGA - x.FG)
        - x.lg_VOP * 0.44 * (0.44 + 0.56 * x.lg_DRBp) * (x.FTA - x.FT)
        + x.lg_VOP * (1 - x.lg_DRBp) * (x.TRB - x.ORB)
        + x.lg_VOP * x.lg_DRBp * x.ORB
        + x.lg_VOP * x.STL
        + x.lg_VOP * x.lg_DRBp * x.BLK
        - x.PF * ((x.lg_FT / x.lg_PF) - 0.44 * (x.lg_FTA / x.lg_PF) * x.lg_VOP)
    )


def team_ratings(tg: pd.DataFrame, home: pd.DataFrame | None, ridge: float = 2.0) -> pd.DataFrame:
    """시즌별 팀 레이팅 (100 possession당 득실차 기준, SRS/KenPom 방식).
    margin_per100 = r_team - r_opp + HCA*home  를 ridge 최소제곱으로 푼다.
    ridge는 경기 수가 적은 팀(특히 2014-16)의 레이팅을 0(평균) 쪽으로 당긴다."""
    g = tg[["season", "game_id", "team_id", "opponent_team_id", "PTS", "opp_PTS", "poss"]].copy()
    g["y"] = 100 * (g.PTS - g.opp_PTS) / g.poss
    if home is not None:
        g = g.merge(home, on="game_id", how="left")
        g["h"] = np.where(g.neutral.fillna(False).astype(bool), 0.0,
                          np.where(g.team_id == g.home_id, 1.0,
                                   np.where(g.opponent_team_id == g.home_id, -1.0, 0.0)))
    else:
        g["h"] = 0.0
    out = []
    for season, d in g.groupby("season"):
        teams = np.unique(np.concatenate([d.team_id.values, d.opponent_team_id.values]))
        idx = {t: i for i, t in enumerate(teams)}
        n, k = len(d), len(teams)
        X = np.zeros((n, k + 1))
        X[np.arange(n), d.team_id.map(idx).values] = 1.0
        X[np.arange(n), d.opponent_team_id.map(idx).values] = -1.0
        X[:, k] = d.h.values
        # ridge (HCA 항은 벌점 없음)
        R = np.sqrt(ridge) * np.eye(k + 1)[:k]
        A = np.vstack([X, R])
        b = np.concatenate([d.y.values, np.zeros(k)])
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        r = coef[:k] - coef[:k].mean()
        out.append(pd.DataFrame({"season": season, "team_id": teams, "rating": r,
                                 "games": [((d.team_id == t).sum()) for t in teams]}))
        hca = coef[k]
    res = pd.concat(out, ignore_index=True)
    print(f"  홈 이점(마지막 시즌 추정): {hca:+.1f} 점/100poss" if home is not None else "  (games 없음 → 홈 이점 미반영)")
    return res


def compute_player_seasons(df: pd.DataFrame, home: pd.DataFrame | None = None):
    # 팀-경기 합계 (선수 합) 및 상대팀 합계
    tg = df.groupby(["season", "game_id", "team_id"])[S].sum().reset_index()
    opp = tg.rename(columns={c: "opp_" + c for c in S}).rename(columns={"team_id": "opp_id"})
    tg = tg.merge(df[["game_id", "team_id", "opponent_team_id"]].drop_duplicates(),
                  on=["game_id", "team_id"], how="left")
    tg = tg.merge(opp, left_on=["season", "game_id", "opponent_team_id"],
                  right_on=["season", "game_id", "opp_id"], how="inner")
    # 양 팀 기록이 모두 있는 경기만 사용 (상대가 데이터에 없는 경기 제외)

    def poss(fga, orb, tov, fta):
        return fga - orb + tov + 0.44 * fta

    tg["poss"] = 0.5 * (poss(tg.FGA, tg.ORB, tg.TOV, tg.FTA)
                        + poss(tg.opp_FGA, tg.opp_ORB, tg.opp_TOV, tg.opp_FTA))
    tg["team_min"] = tg["MP"] / 5.0

    # 팀-시즌
    ts = tg.groupby(["season", "team_id"]).agg(
        tm_FG=("FG", "sum"), tm_AST=("AST", "sum"),
        tm_poss=("poss", "sum"), tm_min=("team_min", "sum")).reset_index()
    ts["tm_pace"] = 40 * ts["tm_poss"] / ts["tm_min"]

    # 리그-시즌 상수
    lg = tg.groupby("season")[S].sum()
    lg["poss"] = tg.groupby("season")["poss"].sum()
    lg["min"] = tg.groupby("season")["team_min"].sum()
    lg["pace"] = 40 * lg["poss"] / lg["min"]
    lg["VOP"] = lg["PTS"] / (lg["FGA"] - lg["ORB"] + lg["TOV"] + 0.44 * lg["FTA"])
    lg["DRBp"] = (lg["TRB"] - lg["ORB"]) / lg["TRB"]
    lg["factor"] = (2 / 3) - (0.5 * (lg["AST"] / lg["FG"])) / (2 * (lg["FG"] / lg["FT"]))
    lg = lg[["pace", "VOP", "DRBp", "factor", "FT", "FTA", "PF"]].add_prefix("lg_").reset_index()

    # 선수-시즌 (팀 바뀐 경우 팀별로 따로 계산 후 합침)
    used_games = tg[["game_id", "team_id"]].drop_duplicates()
    pdf = df.merge(used_games, on=["game_id", "team_id"])
    ps = pdf.groupby(["season", "athlete_id", "team_id"]).agg(
        name=("athlete_display_name", "last"),
        team=("team_display_name", "last"),
        team_location=("team_location", "last"),
        G=("game_id", "nunique"),
        **{c: (c, "sum") for c in S}).reset_index()
    ps = ps.merge(ts, on=["season", "team_id"]).merge(lg, on="season")

    uPER = unadjusted_per(ps)
    ps["aPER"] = (ps.lg_pace / ps.tm_pace) * uPER

    # 시즌별 리그 평균(출전시간 가중)이 15가 되도록 정규화
    lg_aper = ps.groupby("season").apply(lambda g: np.average(g.aPER, weights=g.MP))
    ps["PER"] = ps.aPER * 15 / ps.season.map(lg_aper)
    ps["PER_plus"] = 100 * ps.PER / 15

    # ---------------- 상대 수준 보정 ----------------
    print("팀 레이팅 추정...")
    ratings = team_ratings(tg, home)
    rt = ratings.rename(columns={"team_id": "opponent_team_id", "rating": "opp_rating"})[
        ["season", "opponent_team_id", "opp_rating"]]

    # 경기 단위 PER (시즌 상수 사용 → 시즌 PER = 경기 PER의 MP 가중평균)
    pg = pdf.merge(ts, on=["season", "team_id"]).merge(lg, on="season").merge(
        rt, on=["season", "opponent_team_id"], how="left")
    pg["PER_g"] = (pg.lg_pace / pg.tm_pace) * unadjusted_per(pg) * 15 / pg.season.map(lg_aper)

    # 같은 선수-시즌 안에서: 상대가 1점(100poss당) 강해지면 PER이 얼마나 변하나 (MP 가중, 10분 이상 경기)
    f = pg[(pg.MP >= 10) & pg.opp_rating.notna()].copy()
    key = ["season", "athlete_id", "team_id"]
    w = f.MP
    xm = f.groupby(key).apply(lambda g: np.average(g.opp_rating, weights=g.MP)).rename("xm")
    ym = f.groupby(key).apply(lambda g: np.average(g.PER_g, weights=g.MP)).rename("ym")
    f = f.join(xm, on=key).join(ym, on=key)
    beta = np.sum(w * (f.opp_rating - f.xm) * (f.PER_g - f.ym)) / np.sum(w * (f.opp_rating - f.xm) ** 2)
    print(f"  선수 내부 기울기 beta = {beta:+.3f}  (상대 레이팅 +1 → PER {beta:+.3f})")

    # 선수-시즌 SOS = 출전시간 가중 평균 상대 레이팅
    sos = pg[pg.opp_rating.notna()].groupby(key).apply(
        lambda g: np.average(g.opp_rating, weights=g.MP)).rename("SOS").reset_index()
    ps = ps.merge(sos, on=key, how="left")
    lg_sos = ps.groupby("season").apply(lambda g: np.average(g.SOS.fillna(0), weights=g.MP))
    ps["SOS_rel"] = ps.SOS - ps.season.map(lg_sos)
    # 약한 일정(SOS_rel<0)이면 beta<0 이므로 PER을 깎고, 강한 일정이면 올려준다
    ps["PER_adj"] = ps.PER - beta * ps.SOS_rel.fillna(0)
    lg_adj = ps.groupby("season").apply(lambda g: np.average(g.PER_adj, weights=g.MP))
    ps["PER_adj"] = ps.PER_adj * 15 / ps.season.map(lg_adj)        # 평균 15 유지
    ps["PER_adj_plus"] = 100 * ps.PER_adj / 15
    ps = ps.merge(ratings.rename(columns={"rating": "team_rating"})[["season", "team_id", "team_rating"]],
                  on=["season", "team_id"], how="left")
    ratings.to_csv(OUT / "team_ratings.csv", index=False)

    # 보조 지표
    ps["TS%"] = ps.PTS / (2 * (ps.FGA + 0.44 * ps.FTA))
    ps["PTS_per40"] = 40 * ps.PTS / ps.MP
    ps["TRB_per40"] = 40 * ps.TRB / ps.MP
    ps["AST_per40"] = 40 * ps.AST / ps.MP
    ps["MPG"] = ps.MP / ps.G

    # 상대 지표: TS+ (리그 평균 = 100)
    lg_ts = ps.groupby("season").apply(lambda g: g.PTS.sum() / (2 * (g.FGA.sum() + 0.44 * g.FTA.sum())))
    ps["TS_plus"] = 100 * ps["TS%"] / ps.season.map(lg_ts)

    # 시즌 내 백분위 (최소 출전 시간 충족자 기준)
    ps["min_share"] = ps.MP / ps.tm_min
    q = (ps.min_share >= MIN_MIN_SHARE) & (ps.G >= MIN_GAMES)
    ps["qualified"] = q
    for col in ["PER", "PER_adj", "TS_plus", "PTS_per40"]:
        ps.loc[q, col + "_pctl"] = ps[q].groupby("season")[col].rank(pct=True) * 100
        ps.loc[q, col + "_rank"] = ps[q].groupby("season")[col].rank(ascending=False, method="min")
    ps["n_qualified"] = ps.season.map(ps[q].groupby("season").size())

    keep = ["season", "athlete_id", "name", "team", "team_location", "team_id", "G", "MP", "MPG",
            "PTS", "TRB", "AST", "STL", "BLK", "TOV", "FG", "FGA", "3P", "3PA", "FT", "FTA",
            "PER", "PER_plus", "PER_adj", "PER_adj_plus", "SOS_rel", "team_rating", "TS%", "TS_plus", "PTS_per40", "TRB_per40", "AST_per40",
            "min_share", "qualified", "PER_pctl", "PER_rank", "PER_adj_pctl", "PER_adj_rank", "TS_plus_pctl", "PTS_per40_pctl", "n_qualified"]
    return ps[keep].sort_values(["season", "PER"], ascending=[True, False])


# ---------------------------------------------------------------------------
# 매칭
# ---------------------------------------------------------------------------
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower()
    s = re.sub(r"\b(jr|sr|ii|iii)\b", "", s)
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return re.sub(r"\s+", " ", s).strip()


def norm_school(s: str) -> str:
    s = re.sub(r"\(.*?\)", "", str(s))               # "Miami (FL)" → "Miami"
    s = norm(s)
    s = re.sub(r"^the ", "", s)
    s = re.sub(r"^university of (the )?", "", s)       # "University of the Pacific" → "pacific"
    s = re.sub(r" (university|college)$", "", s)       # "Rutgers University" → "rutgers"
    return s.strip()


def school_keys(college: str):
    k = norm_school(college)
    return [norm(x) for x in SCHOOL_ALIASES.get(k, [k])]


def school_match(college: str, team_loc: str, team_disp: str) -> bool:
    tl, td = norm(team_loc), norm(team_disp)
    for k in school_keys(college):
        # location 완전 일치만 인정 ("Miami (OH)"가 "Miami (FL)"에, "North Carolina A&T"가 UNC에 걸리지 않도록)
        if tl == k or td == k or (not tl and td.startswith(k + " ")):
            return True
    return False


def load_draft_list():
    """scrape_bref.py 결과(out/draft_bref.csv)가 있으면 전 라운드 명단을, 없으면 위의 1~3순위 목록을 쓴다."""
    f = OUT / "draft_bref.csv"
    if not f.exists():
        print("(out/draft_bref.csv 없음 → 내장 1~3순위 목록 사용)")
        return DRAFT
    d = pd.read_csv(f)
    print(f"out/draft_bref.csv 사용: {len(d)}명")
    out = []
    for r in d.itertuples():
        college = r.college if isinstance(r.college, str) and r.college.strip() else None
        out.append((int(r.draft_year), int(r.pick), r.player, college))
    return out


def match_picks(ps: pd.DataFrame, entries=None, window_years=6, first_name_step=True) -> pd.DataFrame:
    players = ps[["athlete_id", "name", "team_location", "team", "season", "MP"]].copy()
    players["nname"] = players["name"].map(norm)
    teams = players[["team_location", "team"]].drop_duplicates()
    school_cache = {}

    def teams_of(college):
        if college not in school_cache:
            school_cache[college] = set(teams.team[[school_match(college, a, b) for a, b in
                                                    zip(teams.team_location, teams.team)]])
        return school_cache[college]

    rows = []
    for year, pick, name, college in (entries if entries is not None else load_draft_list()):
        rec = {"draft_year": year, "pick": pick, "player": name, "college": college,
               "athlete_id": None, "method": None, "note": ""}
        if entries is None and (year, pick) in MANUAL_OVERRIDES:
            rec.update(athlete_id=MANUAL_OVERRIDES[(year, pick)], method="manual")
            rows.append(rec)
            continue
        if year < FIRST_SEASON:
            rec["method"] = "before_data"
            rows.append(rec)
            continue
        if college is None:
            rec["method"] = "non-NCAA"
            rows.append(rec)
            continue

        window = players[(players.season <= year) & (players.season >= year - window_years)]
        at_school = window[window.team.isin(teams_of(college))]
        n = norm(name)
        names = {n} | {norm(a) for a in NAME_ALIASES.get(name, [])}

        # 1) 이름(또는 별칭) 완전 일치 + 학교 일치
        cand = at_school[at_school.nname.isin(names)]
        method = "name+school"
        # 1-b) 가운데 이름이 끼어 있는 경우 (예: 'Cyesha Damian Goree') → 이름 첫 단어 + 마지막 단어가 같으면 일치
        if cand.empty:
            fl = lambda x: (x.split(" ")[0], x.split(" ")[-1]) if x else ("", "")
            keys = {fl(x) for x in names}
            cand = at_school[at_school.nname.map(fl).isin(keys)]
            method = "name+school(middle name)"
        # 2) 이름 유사(0.85↑) + 학교 일치  (예: 하이픈, 결혼 후 성 변경, 이니셜)
        if cand.empty:
            sim = at_school.nname.map(lambda x: SequenceMatcher(None, x, n).ratio())
            cand = at_school[sim >= 0.85]
            method = "fuzzy_name+school"
        # 3) 학교 불일치(전학 등) → 이름 완전 일치만
        if cand.empty:
            cand = window[window.nname.isin(names)]
            method = "name_only"
        # 4) 성이 바뀐 경우(결혼 등): 이름(first name) + 학교 + 드래프트 직전 시즌 출전 → 유일할 때만
        if cand.empty and first_name_step:
            first = n.split(" ")[0]
            recent = at_school[at_school.season >= year - 1]
            cand = recent[recent.nname.str.split(" ").str[0] == first]
            if cand.athlete_id.nunique() != 1:
                cand = cand.iloc[0:0]
            method = "first_name+school(확인필요)"

        ids = cand.athlete_id.unique()
        if len(ids) == 1:
            rec.update(athlete_id=int(ids[0]), method=method)
        elif len(ids) > 1:
            # 여러 후보 → 출전시간 가장 많은 쪽, 하지만 플래그
            best = cand.groupby("athlete_id").MP.sum().idxmax()
            rec.update(athlete_id=int(best), method=method + "_ambiguous",
                       note=f"candidates={list(map(int, ids))}")
        else:
            rec.update(method="NOT_FOUND")
        if rec["athlete_id"] is not None and method != "name+school":
            matched_names = cand[cand.athlete_id == rec["athlete_id"]].name.unique()
            rec["note"] += f" matched_as={list(matched_names)}"
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_picks(matches: pd.DataFrame, ps: pd.DataFrame) -> pd.DataFrame:
    out = []
    cols = ["season", "team", "G", "MPG", "PER", "PER_plus", "PER_rank", "PER_pctl",
            "PER_adj_plus", "PER_adj_rank", "PER_adj_pctl", "SOS_rel", "team_rating",
            "TS_plus", "PTS_per40", "TRB_per40", "AST_per40", "n_qualified", "qualified"]
    for _, m in matches.iterrows():
        base = m.to_dict()
        if pd.isna(m.athlete_id):
            out.append(base)
            continue
        seasons = ps[(ps.athlete_id == m.athlete_id) & (ps.season <= m.draft_year)]
        if seasons.empty:
            base["note"] = (base.get("note") or "") + " no_seasons_with_stats"
            out.append(base)
            continue
        base["college_seasons_in_data"] = seasons.season.nunique()
        last = seasons[seasons.season == seasons.season.max()].sort_values("MP").iloc[-1]
        q = seasons[seasons.qualified]
        best = (q if not q.empty else seasons).sort_values("PER").iloc[-1]
        for c in cols:
            base["last_" + c] = last[c]
            base["best_" + c] = best[c]
        if last.season != m.draft_year:
            base["note"] = (base.get("note") or "") + f" last_college_season={int(last.season)}"
        out.append(base)
    return pd.DataFrame(out)


def load_home(folder: Path):
    """games 테이블에서 경기별 홈팀/중립 여부. 컬럼 이름이 다르면 None (홈 이점 없이 진행)."""
    f = folder / "games.parquet"
    if not f.exists():
        return None
    g = pd.read_parquet(f)
    hid = next((c for c in ["home_id", "home_team_id"] if c in g.columns), None)
    gid = next((c for c in ["game_id", "id"] if c in g.columns), None)
    neu = next((c for c in ["neutral_site", "neutral"] if c in g.columns), None)
    if hid is None or gid is None:
        print(f"  games에서 홈팀 컬럼을 못 찾음 → 홈 이점 미반영. 컬럼: {list(g.columns)[:30]}")
        return None
    out = pd.DataFrame({"game_id": g[gid], "home_id": g[hid],
                        "neutral": g[neu] if neu else False}).drop_duplicates("game_id")
    return out


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
    OUT.mkdir(exist_ok=True)

    print("game_box 로딩...")
    raw = load_game_box(folder)
    df = clean(raw.copy())

    cov = coverage(raw, df)
    cov.to_csv(OUT / "coverage_by_season.csv")
    print("\n[시즌별 커버리지] stat_coverage%가 낮은 시즌은 지표 신뢰도가 떨어짐")
    print(cov.to_string())

    print("\nPER 계산...")
    ps = compute_player_seasons(df, load_home(folder))
    ps.to_csv(OUT / "player_seasons.csv", index=False)

    # 리그 평균이 정말 15인지 확인
    chk = ps.groupby("season").apply(lambda g: np.average(g.PER, weights=g.MP)).round(2)
    print("시즌별 출전시간 가중 평균 PER (모두 15여야 함):", dict(chk))

    tr = pd.read_csv(OUT / "team_ratings.csv")
    last = tr[tr.season == tr.season.max()].nlargest(8, "rating")
    print(f"\n[{int(tr.season.max())} 팀 레이팅 상위 8] (UConn, South Carolina 등이 위에 있으면 정상)")
    print(last[["team_id", "rating", "games"]].merge(
        ps[["team_id", "team"]].drop_duplicates("team_id"), on="team_id").round(1).to_string(index=False))

    matches = match_picks(ps)
    matches.to_csv(OUT / "pick_matches.csv", index=False)
    print("\n[매칭 방법별 인원]")
    print(matches.method.value_counts().to_string())
    check = matches[~matches.method.isin(["name+school", "before_data", "non-NCAA"])]
    if len(check):
        print("\n[직접 확인이 필요한 행] (NOT_FOUND는 D-II 등 데이터 밖 학교일 수도 있음)")
        print(check[["draft_year", "pick", "player", "college", "athlete_id", "method", "note"]]
              .to_string(index=False))

    summary = summarize_picks(matches, ps)
    summary.to_csv(OUT / "picks_college.csv", index=False)
    show = ["draft_year", "pick", "player", "last_team", "last_PER_plus", "last_PER_adj_plus",
            "last_SOS_rel", "last_PER_rank", "last_PER_adj_rank"]
    show = [c for c in show if c in summary.columns]
    pd.set_option("display.width", 200)
    show = [c for c in show if c in summary.columns]
    print("\n[보정 폭이 큰 드래프티] PER+ → 보정 PER+ (SOS_rel: 리그 평균 대비 일정 강도)")
    sm = summary.dropna(subset=["last_PER_adj_plus"]).copy()
    sm["delta"] = sm.last_PER_adj_plus - sm.last_PER_plus
    print("  가장 많이 깎인 선수:")
    print(sm.nsmallest(8, "delta")[show + ["delta"]].round(1).to_string(index=False))
    print("  가장 많이 오른 선수:")
    print(sm.nlargest(8, "delta")[show + ["delta"]].round(1).to_string(index=False))

    print(f"\n→ 결과는 {OUT.resolve()} 에 저장됨")


if __name__ == "__main__":
    main()
