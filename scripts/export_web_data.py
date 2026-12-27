#!/usr/bin/env python3
"""
웹 페이지용 데이터 내보내기.

사용법 (draft_top3_analysis.py → build_and_plot.py → scrape_bref.py rookie 를 먼저 돌린 뒤):
    python export_web_data.py            # 원본 데이터 폴더 기본값 ./data (컨퍼런스 정보용)

입력:  out/analysis_table.csv, out/player_seasons.csv, out/rookie_bref.csv(있으면)
출력 (site/data/):
    draftees.json     드래프티 1명 = 1객체 (대학 마지막 시즌 기본 스탯 + WNBA 루키 시즌 + 커리어)
    trend_pick.json   S1: 픽 순서별 대학 PER+ 추세선(LOWESS) + 25–75 백분위 밴드
    survival.json     S2: 픽 구간별 Kaplan–Meier 생존 곡선 (요약 문장용)
    survival_grid.json S2: 픽 3개 단위 × 시즌 수 히트맵
    trend_pro.json    S3: 대학 PER+ → WNBA WS/40 추세선 + 밴드
    value.json        S4: 픽 순서별 기대 커리어 WS (2014–2021 드래프트, 데뷔 못 한 선수 = 0)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 스크립트가 scripts/ 폴더 안에 있든 프로젝트 맨 위에 있든, 경로는 프로젝트 폴더 기준
_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "scripts" else _HERE
OUT = ROOT / "out"
SITE = ROOT / "site" / "data"
LAST_SEASON_PLAYED = 2026
FIRST_DATA_SEASON = 2014       # draft_top3_analysis.py 의 FIRST_SEASON 과 같게
MIN_WNBA_G = 40
VALUE_LAST_DRAFT = 2021   # 커리어 WS 비교는 최소 5시즌이 지난 드래프트만


def lowess(x, y, xs, frac=0.35):
    """간단한 LOWESS (tricube 가중 국소 선형회귀)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = max(int(frac * len(x)), 10)
    out = []
    for x0 in xs:
        d = np.abs(x - x0)
        h = np.sort(d)[min(k, len(d)) - 1] + 1e-9
        w = np.clip(1 - (d / h) ** 3, 0, None) ** 3
        W = w.sum()
        xm, ym = (w * x).sum() / W, (w * y).sum() / W
        b = (w * (x - xm) * (y - ym)).sum() / max((w * (x - xm) ** 2).sum(), 1e-9)
        out.append(ym + b * (x0 - xm))
    return np.array(out)


def rolling_quantiles(x, y, xs, half, min_n=8, key="x"):
    rows = []
    for x0 in xs:
        m = np.abs(x - x0) <= half
        if m.sum() >= min_n:
            q = np.percentile(y[m], [25, 50, 75])
            rows.append({key: round(float(x0), 2), "q25": round(q[0], 3), "q50": round(q[1], 3),
                         "q75": round(q[2], 3), "n": int(m.sum())})
    return rows


def kaplan_meier(t, e):
    t, e = np.asarray(t, int), np.asarray(e, bool)
    s, out = 1.0, [1.0]
    for k in range(1, t.max() + 2):
        at_risk = (t >= k - 1).sum()
        ev = ((t == k - 1) & e).sum()
        if at_risk == 0:
            break
        s *= 1 - ev / at_risk
        out.append(s)
    return out


def clean(v, nd=3):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), nd)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def college_last(ps: pd.DataFrame, aid, draft_year, conf=None, look=None):
    if ps is None or aid is None:
        return None
    s = ps[(ps.athlete_id == aid) & (ps.season <= draft_year)]
    if s.empty:
        return None
    r = s[s.season == s.season.max()].sort_values("MP").iloc[-1]
    g = r.G if r.G else np.nan
    pct = lambda a, b: r[a] / r[b] if r[b] > 0 else np.nan
    return {k: clean(v, 3 if k.endswith("%") else 1) for k, v in {
        "season": int(r.season), "team": r.team, "G": r.G, "MPG": r.MP / g,
        "PPG": r.PTS / g, "RPG": r.TRB / g, "APG": r.AST / g, "SPG": r.STL / g, "BPG": r.BLK / g,
        "FG%": pct("FG", "FGA"), "3P%": pct("3P", "3PA"), "FT%": pct("FT", "FTA"),
        "PER+": r.get("PER_plus"), "seasons_in_data": s.season.nunique(),
        # 대학 몇 년차였나: 첫 D-I 시즌 ~ 마지막 시즌 (레드셔트 해 포함). 첫 시즌이 데이터 시작 연도면 그 전이 잘려 있어 모름
        "year_in_school": int(r.season) - int(s.season.min()) + 1 if int(s.season.min()) > FIRST_DATA_SEASON else None,
        "conf": (conf or {}).get((int(r.season), int(r.team_id))) if "team_id" in r else None,
        "logo": ((look or {}).get(int(r.team_id)) or {}).get("logo") if "team_id" in r else None,
        "team_id": int(r.team_id) if "team_id" in r and pd.notna(r.team_id) else None,
        "color": ((look or {}).get(int(r.team_id)) or {}).get("color") if "team_id" in r else None}.items()}


# ESPN 그룹 id → 컨퍼런스 약칭. teams 테이블(현재 소속)에 없는 해체/개편된 컨퍼런스용 보조표
CONF_FALLBACK = {21: "Pac-12", 7: "Big Ten", 2: "ACC", 4: "Big East", 8: "Big 12", 23: "SEC", 43: "Independents"}


def conference_by_season(folder: Path):
    """games의 home/away conference id로 (시즌, 팀) → 컨퍼런스. 이름은 teams 테이블 + 보조표."""
    gp = folder / "games.parquet"
    if not gp.exists():
        print("! data/games.parquet 없음 → 컨퍼런스 정보 생략 (Sankey 비활성)")
        return {}
    g = pd.read_parquet(gp)
    hid = next((c for c in ["home_id", "home_team_id"] if c in g.columns), None)
    aid = next((c for c in ["away_id", "away_team_id"] if c in g.columns), None)
    if not hid or not aid or "home_conference_id" not in g.columns:
        print(f"! games에서 팀/컨퍼런스 컬럼을 못 찾음: {list(g.columns)[:40]}")
        return {}
    rows = pd.concat([
        g[["season", hid, "home_conference_id"]].set_axis(["season", "team_id", "conf_id"], axis=1),
        g[["season", aid, "away_conference_id"]].set_axis(["season", "team_id", "conf_id"], axis=1)])
    rows = rows.dropna()
    mode = rows.groupby(["season", "team_id"]).conf_id.agg(lambda s: s.mode().iloc[0]).reset_index()
    names = dict(CONF_FALLBACK)
    tp = folder / "teams.parquet"
    if tp.exists():
        t = pd.read_parquet(tp)
        if {"conference_id", "conference_short_name"} <= set(t.columns):
            for r in t[["conference_id", "conference_short_name"]].dropna().drop_duplicates().itertuples():
                names[int(r.conference_id)] = str(r.conference_short_name).strip()
    unknown = sorted({int(c) for c in mode.conf_id.unique()} - set(names))
    if unknown:
        print(f"  이름을 모르는 컨퍼런스 id: {unknown} (Sankey에서는 'Other'로 묶임)")
    return {(int(r.season), int(r.team_id)): names.get(int(r.conf_id), f"conf {int(r.conf_id)}")
            for r in mode.itertuples()}


# ---------------------------------------------------------------------------
# 시도 수 보정(경험적 베이즈) + 리그 대비 σ 정규화
# ---------------------------------------------------------------------------
RATES = [("FG%", "FG", "FGA"), ("3P%", "3P", "3PA"), ("FT%", "FT", "FTA")]
COUNTS = [("PTS40", "PTS"), ("TRB40", "TRB"), ("AST40", "AST")]


def beta_prior(made, att):
    """리그-시즌 안에서 비율의 '진짜' 분포를 베타분포로 추정 (적률법). 반환: (평균 m, 강도 k=α+β)"""
    made, att = np.asarray(made, float), np.asarray(att, float)
    ok = att > 0
    made, att = made[ok], att[ok]
    if len(att) < 10:
        return None
    m = made.sum() / att.sum()
    p = made / att
    var_obs = np.average((p - m) ** 2, weights=att)
    # 베타-이항 분포에서 Var(p_i) = m(1-m)·[1/n_i + (1 - 1/n_i)·ρ],  ρ = 1/(k+1).
    # 분산을 시도 수(n_i)로 가중했으므로 잡음 항도 같은 가중으로 평균해야 한다: Σn_i·(1/n_i)/Σn_i = N/Σn_i.
    # (예전에는 여기를 단순평균 mean(1/n_i)로 써서, 시도 1–2개짜리 선수들 때문에 잡음이 관측 분산보다 크게 잡혔다.
    #  그 결과 분산이 바닥값에 걸려 k≈2만이 되었고, 모든 선수의 성공률이 리그 평균으로 뭉개졌다.)
    r = len(att) / att.sum()
    rho = (var_obs / (m * (1 - m)) - r) / (1 - r) if r < 1 else 0.0
    rho = min(max(rho, 1e-3), 0.5)                    # k를 1–999 사이로 제한
    k = 1 / rho - 1
    return m, k


def shrink(made, att, prior):
    if prior is None or att is None or np.isnan(att) or att <= 0:
        return np.nan
    m, k = prior
    return (made + m * k) / (att + k)


def league_tables(ps_all: pd.DataFrame, wnba: pd.DataFrame | None):
    """시즌별 (prior, 평균, 표준편차). college: D-I 자격 선수, wnba: 10경기·10분 이상."""
    out = {"college": {}, "wnba": {}}
    for season, g in ps_all.groupby("season"):
        q = g[g.qualified] if "qualified" in g else g[g.MP >= 200]
        st = {}
        for key, mk, ak in RATES:
            pr = beta_prior(g[mk], g[ak])
            vals = np.array([shrink(a, b, pr) for a, b in zip(q[mk], q[ak])])
            st[key] = {"prior": pr, "mean": np.nanmean(vals), "sd": np.nanstd(vals)}
        for key, ck in COUNTS:
            v = 40 * q[ck] / q.MP
            st[key] = {"mean": v.mean(), "sd": v.std()}
        out["college"][int(season)] = st
    if wnba is not None and len(wnba):
        w = wnba.copy()
        for c in ["G", "MPG", "PPG", "RPG", "APG", "FGM_pg", "FGA_pg", "3PM_pg", "3PA_pg", "FTM_pg", "FTA_pg"]:
            w[c] = pd.to_numeric(w.get(c), errors="coerce")
        for season, g in w.groupby("season"):
            q = g[(g.G >= 10) & (g.MPG >= 10)]
            st = {}
            for key, (mk, ak) in zip(["FG%", "3P%", "FT%"], [("FGM_pg", "FGA_pg"), ("3PM_pg", "3PA_pg"), ("FTM_pg", "FTA_pg")]):
                pr = beta_prior(g[mk] * g.G, g[ak] * g.G)
                vals = np.array([shrink(a * n, b * n, pr) for a, b, n in zip(q[mk], q[ak], q.G)])
                st[key] = {"prior": pr, "mean": np.nanmean(vals), "sd": np.nanstd(vals)}
            for key, ck in [("PTS40", "PPG"), ("TRB40", "RPG"), ("AST40", "APG")]:
                v = 40 * q[ck] / q.MPG
                st[key] = {"mean": v.mean(), "sd": v.std()}
            out["wnba"][int(season)] = st
    return out


def zpack(vals: dict, lg: dict | None):
    """vals: {stat: (값, 시도수 또는 None[, 보정 전 실제 값])} → {stat: {v, att, z[, raw]}}
    v는 시도 수 보정을 거친 값(σ 계산용), raw는 선수가 실제로 기록한 성공률(화면에 그대로 보여줄 값)."""
    res = {}
    for k, tup in vals.items():
        v, att = tup[0], tup[1]
        z = None
        if lg and k in lg and v is not None and not np.isnan(v) and lg[k]["sd"] > 0:
            z = (v - lg[k]["mean"]) / lg[k]["sd"]
        res[k] = {"v": clean(v, 4), "att": clean(att, 0), "z": clean(z, 3)}
        if len(tup) > 2:
            res[k]["raw"] = clean(tup[2], 4)
    return res


def team_look(folder: Path):
    """대학 팀 id → {logo, color} (대회 데이터셋 teams 테이블)."""
    tp = folder / "teams.parquet"
    if not tp.exists():
        return {}
    t = pd.read_parquet(tp)
    idc = next((c for c in ["team_id", "id"] if c in t.columns), None)
    logo = next((c for c in ["logo", "team_logo", "logo_href", "logos_href"] if c in t.columns), None)
    col = next((c for c in ["color", "team_color"] if c in t.columns), None)
    if not idc:
        return {}
    out = {}
    for r in t.to_dict("records"):
        c = r.get(col) if col else None
        lg_ = r.get(logo) if logo else None
        out[int(r[idc])] = {"logo": lg_ if isinstance(lg_, str) and lg_.startswith("http") else None,
                            "color": f"#{c}" if isinstance(c, str) and len(c) in (3, 6) else None}
    if not logo:
        print(f"  teams에 로고 컬럼이 없음: {list(t.columns)[:30]}")
    return out


WNBA_TEAM_NAME = {
    "ATL": "Atlanta Dream", "CHI": "Chicago Sky", "CON": "Connecticut Sun", "DAL": "Dallas Wings", "IND": "Indiana Fever",
    "LAS": "Los Angeles Sparks", "LVA": "Las Vegas Aces", "MIN": "Minnesota Lynx", "NYL": "New York Liberty", "PHO": "Phoenix Mercury",
    "SAS": "San Antonio Stars", "SEA": "Seattle Storm", "TUL": "Tulsa Shock", "WAS": "Washington Mystics", "GSV": "Golden State Valkyries",
    "TOR": "Toronto Tempo", "POR": "Portland Fire",
}


def college_look_by_name(folder: Path):
    """학교 이름(정규화) → {logo, color, team_id}. 대학 기록이 데이터 밖(2014 이전 등)인 선수의 헤더용."""
    tp = folder / "teams.parquet"
    if not tp.exists():
        return {}
    try:
        from draft_top3_analysis import norm_school
    except Exception:
        norm_school = lambda s: str(s).lower().strip()
    t = pd.read_parquet(tp)
    idc = next((c for c in ["team_id", "id"] if c in t.columns), None)
    logo = next((c for c in ["logo", "team_logo", "logo_href", "logos_href"] if c in t.columns), None)
    col = next((c for c in ["color", "team_color"] if c in t.columns), None)
    names = [c for c in ["location", "display_name", "short_display_name", "name", "team"] if c in t.columns]
    out = {}
    for r in t.to_dict("records"):
        c, lg_ = (r.get(col) if col else None), (r.get(logo) if logo else None)
        v = {"logo": lg_ if isinstance(lg_, str) and lg_.startswith("http") else None,
             "color": f"#{c}" if isinstance(c, str) and len(c) in (3, 6) else None,
             "team_id": int(r[idc]) if idc and pd.notna(r[idc]) else None}
        for n in names:
            if isinstance(r.get(n), str):
                out.setdefault(norm_school(r[n]), v)
    return out


def main():
    SITE.mkdir(parents=True, exist_ok=True)
    # 실제로 존재하는 폴더 인자만 사용 (zsh에서 주석이 인자로 넘어오는 경우 등은 무시)
    folder = next((Path(a) for a in sys.argv[1:] if Path(a).is_dir()), ROOT / "data")
    conf = conference_by_season(folder)
    look = team_look(folder)
    t = pd.read_csv(OUT / "analysis_table.csv")
    metric = "college_metric" if "college_metric" in t.columns else "last_PER_plus"

    ps = None
    lg = {"college": {}, "wnba": {}}
    # 언드래프티 (scrape_bref.py undrafted → draft_top3_analysis.py 가 만든 대학 매칭)
    ub = pd.read_csv(OUT / "undrafted_bref.csv") if (OUT / "undrafted_bref.csv").exists() else None
    uc = pd.read_csv(OUT / "undrafted_college.csv") if (OUT / "undrafted_college.csv").exists() else None
    u_ids = set(uc.athlete_id.dropna()) if uc is not None and "athlete_id" in uc else set()
    if (OUT / "player_seasons.csv").exists():
        ps_all = pd.read_csv(OUT / "player_seasons.csv")
        wnba = pd.read_csv(OUT / "wnba_league.csv") if (OUT / "wnba_league.csv").exists() else None
        if wnba is None:
            print("! out/wnba_league.csv 없음 → 'python scrape_bref.py league' 를 먼저 실행하면 σ 비교가 켜집니다")
        if {"FG", "FGA"} <= set(ps_all.columns):
            lg = league_tables(ps_all, wnba)
        ps = ps_all[ps_all.athlete_id.isin(set(t.athlete_id.dropna()) | u_ids)]
        need = {"FG", "FGA", "3P", "3PA", "FT", "FTA", "STL", "BLK"}
        if not need <= set(ps.columns):
            print("! player_seasons.csv에 슈팅 컬럼이 없음 → draft_top3_analysis.py 최신 버전으로 다시 실행하세요")
            for c in need - set(ps.columns):
                ps[c] = np.nan

    bio = {}
    if (OUT / "bio_bref.csv").exists():
        for r in pd.read_csv(OUT / "bio_bref.csv").to_dict("records"):
            if isinstance(r.get("birth_country"), str) or isinstance(r.get("birth_place"), str):
                bio[r["player_url"]] = {"cc": r["birth_country"] if isinstance(r.get("birth_country"), str) else None,
                                        "place": r["birth_place"] if isinstance(r.get("birth_place"), str) else None}
    else:
        print("! out/bio_bref.csv 없음 → 'python scrape_bref.py bio' 를 돌리면 대학 없는 선수 카드에 출생 국가 지도가 나옵니다")
    # 팀 성적: 드래프트 직전 시즌 승률 (드래프트한 팀 기준). 연고 이전 팀은 이전 이름으로 찾음
    team_pct = {}
    if (OUT / "standings.csv").exists():
        for r in pd.read_csv(OUT / "standings.csv").to_dict("records"):
            team_pct[(int(r["season"]), str(r["team"]).strip())] = r["pct"]
    else:
        print("! out/standings.csv 없음 → 'python scrape_bref.py standings' 를 돌리면 약팀/강팀 섹션이 나옵니다")
    PREV_NAME = {("Dallas Wings", 2015): "Tulsa Shock", ("Las Vegas Aces", 2017): "San Antonio Stars",
                 ("San Antonio Stars", 2013): "San Antonio Silver Stars"}     # 2013년까지 팀 이름이 Silver Stars
    def prev_pct(team, year):
        if not isinstance(team, str):
            return None
        t = team.strip()
        v = team_pct.get((year - 1, PREV_NAME.get((t, year - 1), t)))
        return None if v is None or pd.isna(v) else round(float(v), 3)
    rookie = {}
    if (OUT / "rookie_bref.csv").exists():
        rk = pd.read_csv(OUT / "rookie_bref.csv")
        for r in rk.to_dict("records"):
            rookie[r["player_url"]] = {k.replace("rookie_", ""): clean(v, 3 if k.endswith("%") else 1)
                                       for k, v in r.items() if k != "player_url"}
        # 드래프트 연도보다 이른 '루키 시즌'은 선수 페이지의 대학 기록 표를 잘못 읽은 것 → 버림
        dy = pd.read_csv(OUT / "draft_bref.csv")[["player_url", "draft_year"]].dropna().drop_duplicates("player_url")
        dy = dict(zip(dy.player_url, dy.draft_year))
        bad = [u for u, v in rookie.items() if u in dy and v.get("season") is not None and v["season"] < dy[u]]
        for u in bad:
            del rookie[u]
        if bad:
            print(f"! 드래프트 전 시즌이 루키로 잡힌 {len(bad)}명 제외 (대학 기록 표 오인)")
    else:
        print("! out/rookie_bref.csv 없음 → 'python scrape_bref.py rookie' 를 먼저 실행하면 루키 시즌이 카드에 나옵니다")

    def college_z(aid, year):
        if ps is None or aid is None:
            return None
        s_ = ps[(ps.athlete_id == aid) & (ps.season <= year)]
        if s_.empty:
            return None
        r_ = s_[s_.season == s_.season.max()].sort_values("MP").iloc[-1]
        L = lg["college"].get(int(r_.season))
        if not L:
            return None
        vals = {k: (shrink(r_[mk], r_[ak], L[k]["prior"]), r_[ak], r_[mk] / r_[ak] if r_[ak] > 0 else np.nan)
                for k, mk, ak in RATES}
        vals.update({k: (40 * r_[ck] / r_.MP, None) for k, ck in COUNTS})
        return zpack(vals, L)

    def rookie_z(rk):
        if not rk or not rk.get("season"):
            return None
        L = lg["wnba"].get(int(rk["season"]))
        G = rk.get("G") or 0
        def g_(k):
            v = rk.get(k)
            return np.nan if v is None else float(v)
        vals = {}
        for key, (mk, ak) in zip(["FG%", "3P%", "FT%"], [("FGM_pg", "FGA_pg"), ("3PM_pg", "3PA_pg"), ("FTM_pg", "FTA_pg")]):
            made, att = g_(mk) * G, g_(ak) * G
            pr = L[key]["prior"] if L else None
            listed = rk.get(key)                 # Basketball Reference에 적힌 실제 성공률 (경기당 값으로 역산한 것보다 정확)
            raw = float(listed) if listed is not None else (made / att if att and att > 0 else np.nan)
            vals[key] = (shrink(made, att, pr) if pr else (made / att if att else np.nan), att, raw)
        mpg = g_("MPG")
        for key, ck in [("PTS40", "PPG"), ("TRB40", "RPG"), ("AST40", "APG")]:
            vals[key] = (40 * g_(ck) / mpg if mpg else np.nan, None)
        return zpack(vals, L)

    people = []
    for r in t.to_dict("records"):
        aid = r.get("athlete_id")
        aid = None if pd.isna(aid) else aid
        people.append({
            "id": f'{int(r["draft_year"])}-{int(r["pick"])}',
            "name": r["player"], "year": int(r["draft_year"]), "pick": int(r["pick"]),
            "round": clean(r.get("round"), 0), "team": clean(r.get("team")), "college": clean(r.get("college")),
            "per": clean(r.get(metric), 1),
            "height": clean(r.get("height_in"), 0), "age": clean(r.get("draft_age"), 1),
            "pos": clean(r.get("position")),
            "yrs": clean(r.get("yrs"), 0) or 0, "g": clean(r.get("wnba_G"), 0),
            "ws": clean(r.get("wnba_WS"), 1), "ws40": clean(r.get("wnba_WS40"), 3),
            "college_last": college_last(ps, aid, int(r["draft_year"]), conf, look),
            "rookie": rookie.get(r.get("player_url")),
            "born": bio.get(r.get("player_url")),
            "team_prev": prev_pct(r.get("team"), int(r["draft_year"])),
            "active": bool((rookie.get(r.get("player_url")) or {}).get("last_season") == LAST_SEASON_PLAYED),
            "per_raw": clean(r.get("last_PER_plus"), 1), "ts": clean(r.get("last_TS_plus"), 1),
            "pts40": None,   # 아래에서 대학 마지막 시즌 기록으로 채움
            "cz": college_z(aid, int(r["draft_year"])),
            "rz": rookie_z(rookie.get(r.get("player_url"))),
        })
    if rookie and not any("last_season" in v for v in rookie.values()):
        print("! rookie_bref.csv에 last_season이 없음 → 'python scrape_bref.py rookie' 를 다시 실행하면 현역 표시(+)가 켜집니다")
    print(f"현역({LAST_SEASON_PLAYED} 시즌 출전) {sum(q['active'] for q in people)}명, "
          f"대학 학년 확인 {sum(1 for q in people if (q['college_last'] or {}).get('year_in_school'))}명")
    nolog = sorted({(q["college_last"] or {}).get("team") or q.get("college") for q in people
                    if q.get("college_last") and not q["college_last"].get("logo")} - {None})
    if nolog:
        print(f"데이터셋에 로고가 없는 학교 {len(nolog)}곳 (페이지에서 ESPN 로고로 대체 시도): {nolog}")
    for q in people:
        cl = q["college_last"]
        if cl and cl.get("PPG") is not None and cl.get("MPG"):
            q["pts40"] = round(40 * cl["PPG"] / cl["MPG"], 1)
    if team_pct:
        print(f"드래프트 팀 직전 시즌 승률: {sum(q['team_prev'] is not None for q in people)}명 연결 "
              f"(빠진 팀: {sorted({q['team'] for q in people if q['team_prev'] is None and q.get('team')})})")
    (SITE / "draftees.json").write_text(json.dumps(people, ensure_ascii=False))

    # 언드래프티: 드래프티와 같은 모양(pick 없음, year = 첫 WNBA 시즌)으로 따로 저장
    und = []
    if ub is not None and len(ub):
        # 대학 지표: 드래프티 표에서 쓴 보정 비율 k를 그대로 (college_metric = PER+ − k·(PER+ − 보정 PER+))
        kk = t.dropna(subset=["last_PER_plus", "last_PER_adj_plus", metric]) if metric != "last_PER_plus" else t.iloc[0:0]
        dd = kk.last_PER_plus - kk.last_PER_adj_plus
        k = float(((kk.last_PER_plus - kk[metric])[dd.abs() > 1] / dd[dd.abs() > 1]).median()) if len(kk) else 0.0
        ucm = uc.set_index("player_url") if uc is not None else None
        by_name = college_look_by_name(folder)
        try:
            from draft_top3_analysis import norm_school
        except Exception:
            norm_school = lambda s: str(s).lower().strip()
        for r in ub.to_dict("records"):
            url = r["player_url"]
            m = ucm.loc[url].to_dict() if ucm is not None and url in ucm.index else {}
            aid = m.get("athlete_id")
            aid = None if aid is None or pd.isna(aid) else aid
            y = int(r["entry_year"])
            rk = {kk_.replace("rookie_", ""): clean(v, 3 if kk_.endswith("%") else 1) for kk_, v in r.items()
                  if kk_.startswith("rookie_") and not pd.isna(v)} or None
            per_raw, per_adj = m.get("last_PER_plus"), m.get("last_PER_adj_plus")
            per = per_raw - k * (per_raw - per_adj) if per_raw is not None and per_adj is not None and not pd.isna(per_adj) else per_raw
            cl = college_last(ps, aid, y, conf, look)
            q = {
                "id": f"U-{y}-{re.sub(r'[^a-z]', '', str(r['player']).lower())}", "undrafted": True,
                "name": r["player"], "year": y, "pick": None, "round": None,
                "team": WNBA_TEAM_NAME.get(str(r.get("team")).strip(), clean(r.get("team"))) if r.get("team") not in ("TOT", "2TM", "3TM") else None,
                "college": clean(r.get("college")),
                # 대학 기록이 없어도 학교 이름으로 로고·색을 찾아 둠
                "college_look": by_name.get(norm_school(r["college"])) if isinstance(r.get("college"), str) else None,
                "per": clean(per, 1), "per_raw": clean(per_raw, 1), "ts": clean(m.get("last_TS_plus"), 1),
                "height": clean(r.get("height_in"), 0), "age": clean(r.get("entry_age"), 1), "pos": clean(r.get("position")),
                "yrs": clean(r.get("yrs"), 0) or 0, "g": clean(r.get("wnba_G"), 0),
                "ws": clean(r.get("wnba_WS"), 1), "ws40": clean(r.get("wnba_WS40"), 3),
                "college_last": cl, "rookie": rk,
                "born": {"cc": r["birth_country"], "place": r.get("birth_place") if isinstance(r.get("birth_place"), str) else None}
                        if isinstance(r.get("birth_country"), str) else None,
                "active": bool(rk and rk.get("last_season") == LAST_SEASON_PLAYED),
                "pts40": round(40 * cl["PPG"] / cl["MPG"], 1) if cl and cl.get("PPG") is not None and cl.get("MPG") else None,
                "cz": college_z(aid, y) if aid else None, "rz": rookie_z(rk),
            }
            und.append(q)
        print(f"언드래프티: {len(und)}명 (대학 기록 매칭 {sum(1 for q in und if q['per'] is not None)}명, k={k:.2f})")
    else:
        print("! out/undrafted_bref.csv 없음 → 'python scrape_bref.py undrafted' 후 draft_top3_analysis.py 를 다시 돌리면 언드래프티가 추가됩니다")
    (SITE / "undrafted.json").write_text(json.dumps(und, ensure_ascii=False))

    # S1 ---------------------------------------------------------------
    d = t[t[metric].notna()]
    x, y = d.pick.values.astype(float), d[metric].values.astype(float)
    xs = np.arange(1, int(np.percentile(x, 98)) + 1)
    trend = {"lowess": [{"x": int(a), "y": round(float(b), 1)} for a, b in zip(xs, lowess(x, y, xs))],
             "band": rolling_quantiles(x, y, xs, half=3),
             "spearman": round(float(d[["pick", metric]].corr("spearman").iloc[0, 1]), 2), "n": int(len(d))}
    (SITE / "trend_pick.json").write_text(json.dumps(trend))

    # S2 ---------------------------------------------------------------
    # 생존 그래프는 대학 기록이 필요 없으므로 2003년 이후 드래프트 전체를 씀 (out/draft_history.csv 가 있으면)
    dr = pd.read_csv(OUT / "draft_bref.csv")
    if (OUT / "draft_history.csv").exists():
        dr = pd.concat([pd.read_csv(OUT / "draft_history.csv"), dr], ignore_index=True)
    else:
        print("! out/draft_history.csv 없음 → 'python scrape_bref.py history 2003 2013' 을 먼저 돌리면 생존 그래프가 2003년부터로 넓어집니다")
    dr = dr[dr.pick.notna() & (dr.draft_year <= LAST_SEASON_PLAYED)].drop_duplicates(["draft_year", "pick"], keep="last").copy()
    # 현역 = 2026 시즌 출전: 선수 페이지의 마지막 시즌(2014년 이후 드래프티) + 2026 리그 기록의 이름(그 이전 드래프티)
    nm = lambda s: re.sub(r"[^a-z]", "", str(s).lower())
    act_url = {u for u, v in rookie.items() if v.get("last_season") == LAST_SEASON_PLAYED}
    lg26 = set()
    if (OUT / "wnba_league.csv").exists():
        L = pd.read_csv(OUT / "wnba_league.csv")
        lg26 = {nm(p) for p in L.loc[L.season == LAST_SEASON_PLAYED, "player"]}
    dr["active"] = dr.player_url.isin(act_url) | dr.player.map(nm).isin(lg26)
    s2 = dr.rename(columns={})
    s2["yrs"] = s2.yrs.fillna(0).astype(int)
    s2["observed"] = ~s2.active          # 현역은 커리어가 아직 안 끝남 → 중도절단
    s2["pick"] = s2.pick.astype(int)
    s2["round"] = pd.to_numeric(s2["round"], errors="coerce")
    s2["pick_bucket"] = np.where(s2.pick <= 3, "Picks 1–3", np.where(s2["round"] == 1, "Rest of Round 1",
                                 np.where(s2["round"] == 2, "Round 2", "Round 3")))
    print(f"생존 그래프: {int(s2.draft_year.min())}–{int(s2.draft_year.max())} 드래프트 {len(s2)}명 (현역 {int(s2.active.sum())}명은 중도절단)")
    order = ["Picks 1–3", "Rest of Round 1", "Round 2", "Round 3"]
    surv = []
    for b in order:
        g = s2[s2.pick_bucket == b]
        if len(g):
            surv.append({"group": b, "n": int(len(g)), "never": round(float((g.yrs == 0).mean()), 3),
                         "s": [round(v, 4) for v in kaplan_meier(g.yrs, g.observed)]})
    (SITE / "survival.json").write_text(json.dumps(surv))

    # S2 히트맵: 픽 3개 단위 × 시즌 수, 칸 = k시즌 이상 뛴 비율 (Kaplan–Meier) + 그 시점 at-risk 인원
    MAXK = 15
    s2["bin"] = ((s2.pick - 1) // 3).clip(upper=12)          # 37번 이후(확장팀 해)는 마지막 칸에 합침
    grid = []
    for b, g in s2.groupby("bin"):
        km = kaplan_meier(g.yrs, g.observed)
        lo, hi = int(b * 3 + 1), int(b * 3 + 3)
        label = f"{lo}–{hi}" if b < 12 else f"{lo}+"
        cells = []
        for k in range(1, MAXK + 1):
            v = km[k] if k < len(km) else (km[-1] if (g.yrs >= k - 1).sum() > 0 else None)
            cells.append({"k": k, "v": None if v is None else round(float(v), 3),
                          "at_risk": int((g.yrs >= k - 1).sum())})   # k-1시즌까지 버틴 선수 수
        grid.append({"bin": label, "lo": lo, "hi": hi, "n": int(len(g)),
                     "round": int(g["round"].mode().iloc[0]) if g["round"].notna().any() else None,
                     "never": round(float((g.yrs == 0).mean()), 3), "cells": cells})
    (SITE / "survival_grid.json").write_text(json.dumps(grid))

    # S2 선형: 픽 하나하나의 생존 곡선 (표본 5명 이상인 픽만)
    per_pick = []
    for pk, g in s2.groupby("pick"):
        if len(g) < 5:
            continue
        km = kaplan_meier(g.yrs, g.observed)
        at = [int((g.yrs >= k - 1).sum()) for k in range(1, len(km))]
        per_pick.append({"pick": int(pk), "n": int(len(g)), "never": round(float((g.yrs == 0).mean()), 3),
                         "s": [round(float(v), 3) for v in km], "at_risk": [len(g)] + at})
    (SITE / "survival_by_pick.json").write_text(json.dumps(per_pick))

    # S2 그라데이션: 픽(연속) × 시즌(연속) 평활 생존면
    #  1) 픽별 KM  2) 이웃 픽끼리 가우시안 가중 평균(가중치 = 그 시점 at-risk 인원)  3) 시즌 방향 선형 보간
    KMAX, SIG = 12, 2.5
    picks = [p for p in per_pick if p["pick"] <= 36]
    pk_grid = np.arange(1, 36.01, 0.5)
    k_grid = np.arange(0, KMAX + 0.001, 0.25)
    S = np.zeros((len(pk_grid), KMAX + 1))
    for i, p0 in enumerate(pk_grid):
        for k in range(KMAX + 1):
            num = den = 0.0
            for p in picks:
                if k >= len(p["s"]):
                    continue
                w = np.exp(-0.5 * ((p["pick"] - p0) / SIG) ** 2) * max(p["at_risk"][min(k, len(p["at_risk"]) - 1)], 1)
                num += w * p["s"][k]
                den += w
            S[i, k] = num / den if den > 0 else np.nan
        # 시즌이 늘수록 비율은 줄어야 하므로 단조 감소로 정리, 빈 칸은 직전 값 유지
        row = pd.Series(S[i]).ffill().values
        S[i] = np.minimum.accumulate(row)
    fine = np.array([[np.interp(k, np.arange(KMAX + 1), S[i]) for k in k_grid] for i in range(len(pk_grid))])
    surface = {"picks": pk_grid.round(2).tolist(), "seasons": k_grid.round(2).tolist(),
               "values": fine.round(4).tolist(), "kmax": KMAX, "sigma": SIG,
               "first": int(s2.draft_year.min()), "last": int(s2.draft_year.max()), "n": int(len(s2))}
    (SITE / "survival_surface.json").write_text(json.dumps(surface))

    # S3 ---------------------------------------------------------------
    p = t[t[metric].notna() & (t.wnba_G >= MIN_WNBA_G) & t.wnba_WS40.notna()]
    x, y = p[metric].values.astype(float), p.wnba_WS40.values.astype(float)
    xs = np.linspace(np.percentile(x, 2), np.percentile(x, 98), 40)
    pro = {"lowess": [{"x": round(float(a), 1), "y": round(float(b), 4)} for a, b in zip(xs, lowess(x, y, xs, 0.5))],
           "band": rolling_quantiles(x, y, xs, half=20, min_n=10),
           "spearman": round(float(p[[metric, "wnba_WS40"]].corr("spearman").iloc[0, 1]), 2),
           "n": int(len(p)), "min_g": MIN_WNBA_G}
    (SITE / "trend_pro.json").write_text(json.dumps(pro))

    # S4 ---------------------------------------------------------------
    v = t[(t.draft_year <= VALUE_LAST_DRAFT)].copy()
    v["WS"] = v.wnba_WS.fillna(0)
    x, y = v.pick.values.astype(float), v.WS.values.astype(float)
    xs = np.arange(1, int(np.percentile(x, 99)) + 1)
    exp = lowess(x, y, xs, 0.3)
    value = {"expected": [{"x": int(a), "y": round(float(max(b, 0)), 2)} for a, b in zip(xs, exp)],
             "last_draft": VALUE_LAST_DRAFT, "n": int(len(v))}
    (SITE / "value.json").write_text(json.dumps(value))

    # S0 Sankey: 컨퍼런스 → 드래프트 라운드 → WNBA 커리어 (2014–2021 드래프트, 모두 5시즌 이상 지남)
    MAJOR = ["SEC", "Big Ten", "ACC", "Big 12", "Big East", "Pac-12"]
    def conf_group(q):
        if not q["college"]:
            return "International"
        c = (q["college_last"] or {}).get("conf")
        return c if c in MAJOR else ("Other D-I" if c else "Other D-I")
    def outcome(q):
        y = q["yrs"] or 0
        return "Never played" if y == 0 else "1–2 seasons" if y <= 2 else "3–4 seasons" if y <= 4 else "5+ seasons"
    flows = {}
    for q in people:
        if q["year"] > VALUE_LAST_DRAFT:
            continue
        rd = "Round 1" if q["round"] == 1 else "Round 2" if q["round"] == 2 else "Round 3"
        a, b, c = conf_group(q), rd, outcome(q)
        # 두 번째 단계 링크도 컨퍼런스별로 쪼개 둬야 '한 컨퍼런스의 흐름'을 끝까지 따라갈 수 있음
        flows[(a, b, a)] = flows.get((a, b, a), 0) + 1
        flows[(b, c, a)] = flows.get((b, c, a), 0) + 1
    sank = {"links": [{"source": a, "target": b, "conf": k, "value": v} for (a, b, k), v in flows.items()],
            "first": 2014, "last": VALUE_LAST_DRAFT,
            "order": MAJOR + ["Other D-I", "International", "Round 1", "Round 2", "Round 3",
                              "5+ seasons", "3–4 seasons", "1–2 seasons", "Never played"]}
    (SITE / "sankey.json").write_text(json.dumps(sank))

    n_cl = sum(1 for q in people if q["college_last"])
    n_rk = sum(1 for q in people if q["rookie"])
    print(f"draftees.json: {len(people)}명 (대학 마지막 시즌 {n_cl}명, 루키 시즌 {n_rk}명)")
    n_z = sum(1 for q in people if q["cz"] and q["rz"] and q["rz"]["FG%"]["z"] is not None)
    print(f"σ 비교 가능 (대학·루키 모두 리그 기준 있음): {n_z}명")
    print(f"S1 Spearman {trend['spearman']} | S2 그룹 {len(surv)}개 | S3 n={pro['n']} ρ={pro['spearman']} | S4 n={value['n']}")


if __name__ == "__main__":
    main()
