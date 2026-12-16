#!/usr/bin/env python3
"""
분석 테이블 생성 + 탐색용 그래프 3개.

사용법 (draft_top3_analysis.py, scrape_bref.py 를 먼저 돌린 뒤):
    pip install matplotlib
    python build_and_plot.py

입력: out/draft_bref.csv, out/players_bref.csv, out/picks_college.csv
출력:
    out/analysis_table.csv      선수 1명 = 1행 (드래프트 + 대학 지표 + 신체/나이 + WNBA 결과)
    out/fig1_pick_vs_college.png
    out/fig2_survival_by_pick.png
    out/fig3_college_vs_pro.png
    터미널: 상관계수와 회귀 요약

이 그림들은 방향을 정하기 위한 탐색용 정적 이미지다. 최종 웹 버전은 D3로 다시 그린다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 스크립트가 scripts/ 폴더 안에 있든 프로젝트 맨 위에 있든, 경로는 프로젝트 폴더 기준
_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "scripts" else _HERE
OUT = ROOT / "out"
LAST_SEASON_PLAYED = 2026     # 마지막으로 끝난 WNBA 시즌
MIN_WNBA_G = 40               # WS/40 비교에 넣을 최소 WNBA 경기 수 (표본 노이즈 방지)
K_ADJ = None                  # 상대 보정 강도. None이면 검증에서 고른 최적 k 사용 (0=보정 없음, 1=전체 보정)
M = "college_metric"          # 그림에 쓰는 대학 지표 컬럼 (아래 choose_k에서 생성)

# 색: 검증된 기본 팔레트의 앞 슬롯 (산점도는 3개까지만)
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# 한글 폰트 (Mac: AppleGothic, Windows: Malgun Gothic)
from matplotlib import font_manager
_avail = {f.name for f in font_manager.fontManager.ttflist}
for _f in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
    if _f in _avail:
        plt.rcParams["font.family"] = _f
        break
plt.rcParams["axes.unicode_minus"] = False

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 130,
})


def build() -> pd.DataFrame:
    draft = pd.read_csv(OUT / "draft_bref.csv")
    players = pd.read_csv(OUT / "players_bref.csv")
    college = pd.read_csv(OUT / "picks_college.csv")

    draft["pick"] = draft["pick"].astype(int)
    college["pick"] = college["pick"].astype(int)
    keep_c = ["draft_year", "pick", "athlete_id", "method", "college_seasons_in_data",
              "last_season", "last_G", "last_MPG", "last_PER", "last_PER_plus", "last_PER_pctl",
              "last_TS_plus", "last_PER_adj_plus", "last_SOS_rel", "last_team_rating", "last_PTS_per40", "last_TRB_per40", "last_AST_per40", "last_qualified",
              "best_PER_plus"]
    keep_c = [c for c in keep_c if c in college.columns]
    t = (draft.merge(players, on="player_url", how="left")
              .merge(college[keep_c], on=["draft_year", "pick"], how="left"))

    t["round_grp"] = np.where(t["round"] >= 3, "3+", t["round"].astype("Int64").astype(str))
    # 라운드 경계는 연도마다 다름 (2014–24: 12팀, 2025–: 확장팀) → 픽 번호가 아니라 실제 라운드로 구간화
    t["pick_bucket"] = pd.Categorical(
        np.select([t["pick"] <= 3, t["round"] == 1, t["round"] == 2], ["Picks 1–3", "Rest of Round 1", "Round 2"],
                  default="Round 3+"),
        categories=["Picks 1–3", "Rest of Round 1", "Round 2", "Round 3+"], ordered=True)
    t["possible_seasons"] = LAST_SEASON_PLAYED - t["draft_year"] + 1
    t["ncaa"] = t["college"].notna()
    t.to_csv(OUT / "analysis_table.csv", index=False)
    print(f"분석 테이블: {len(t)}명 (NCAA 매칭+지표 있음: {t.last_PER_plus.notna().sum()}명)")
    return t



def choose_k(t):
    """보정 강도 k별로: 보정 PER+ = PER+ - k*(PER+ - 보정PER+).
    WNBA 성적(WS/40, 40경기 이상)과의 Spearman 상관이 가장 높은 k를 고른다."""
    d = t[t.last_PER_adj_plus.notna()].copy()
    diff = d.last_PER_plus - d.last_PER_adj_plus
    pro = d[(d.wnba_G >= MIN_WNBA_G) & d.wnba_WS40.notna()]
    allp = d[d.draft_year <= 2021].copy()
    allp["WS"] = allp.wnba_WS.fillna(0)
    print("\n[상대 보정 검증] k = 보정 강도 (0=없음, 1=전체)")
    print("   k   WS/40과 상관(40경기+)   커리어 WS와 상관(2014-21 전원)   픽과 상관")
    best, best_r = 0.0, -9
    for k in [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
        m = d.last_PER_plus - k * diff
        r1 = pd.Series(m[pro.index]).corr(pro.wnba_WS40, method="spearman")
        r2 = pd.Series(m[allp.index]).corr(allp.WS, method="spearman")
        r3 = m.corr(d.pick, method="spearman")
        print(f"  {k:4.2f}        {r1:+.3f}                      {r2:+.3f}                 {r3:+.3f}")
        if r1 > best_r:
            best, best_r = k, r1
    k = best if K_ADJ is None else K_ADJ
    print(f"  → 사용할 k = {k}")
    t[M] = t.last_PER_plus - k * (t.last_PER_plus - t.last_PER_adj_plus)
    return k

# ---------------------------------------------------------------------------
def fig1(t):
    """픽 순서 vs 드래프트 직전 대학 시즌 PER+"""
    d = t[t[M].notna()]
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (g, lab) in enumerate([("1", "Round 1"), ("2", "Round 2"), ("3+", "Round 3+")]):
        s = d[d.round_grp == g]
        ax.scatter(s.pick, s[M], s=22, color=C[i], alpha=0.75,
                   edgecolor="white", linewidth=0.8, label=lab, zorder=3)
    # 픽 3개 단위 중앙값 추세
    b = d.groupby((d.pick - 1) // 3).agg(x=("pick", "mean"), y=(M, "median"), n=(M, "size"))
    b = b[b.n >= 5]       # 확장팀 해에만 있는 뒤쪽 픽(표본 몇 명)은 추세선에서 제외
    ax.plot(b.x, b.y, color=TEXT, linewidth=2, label="Median (bins of 3 picks)", zorder=4)
    ax.axhline(100, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(d.pick.max(), 103, "NCAA D-I average = 100", ha="right", color=TEXT2, fontsize=9)
    ax.set_xlabel("Overall draft pick")
    ax.set_ylabel("Final college season PER+ (schedule-adjusted)")
    ax.set_title("Did earlier picks have better college production?", loc="left", color=TEXT, fontsize=12)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_pick_vs_college.png")
    plt.close(fig)

    rho = d[["pick", M]].corr(method="spearman").iloc[0, 1]
    print(f"\n[fig1] Spearman(픽, PER+) = {rho:.2f}  (음수일수록 앞 픽이 대학 성적 좋음)")
    by_year = d.groupby("draft_year").apply(
        lambda g: g[["pick", M]].corr(method="spearman").iloc[0, 1])
    print("  연도별:", {int(k): round(v, 2) for k, v in by_year.items()})


# ---------------------------------------------------------------------------
def kaplan_meier(durations, observed):
    """durations: 뛴 시즌 수, observed: True=리그를 떠남(이벤트), False=아직 진행 중(censored)"""
    df = pd.DataFrame({"t": durations, "e": observed})
    times = np.arange(0, int(df.t.max()) + 1)
    s, surv = 1.0, []
    for k in times:
        if k == 0:
            surv.append(1.0)
            continue
        at_risk_prev = (df.t >= k - 1).sum()
        # k-1시즌 뛰고 떠난 선수 = 이벤트 (시즌 0 = 데뷔도 못함)
        events = ((df.t == k - 1) & df.e).sum()
        if at_risk_prev > 0:
            s *= 1 - events / at_risk_prev
        surv.append(s)
    return times, np.array(surv)


def fig2(t):
    """픽 구간별 'WNBA에서 k시즌 이상 뛴 비율' (Kaplan–Meier)"""
    d = t[t.draft_year <= LAST_SEASON_PLAYED].copy()
    d["yrs"] = d["yrs"].fillna(0)
    # 가능한 시즌을 다 뛰었으면 아직 리그에 있다고 보고 censored 처리
    d["observed"] = d["yrs"] < d["possible_seasons"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (bucket, s) in enumerate(d.groupby("pick_bucket", observed=True)):
        x, y = kaplan_meier(s.yrs.values, s.observed.values)
        ax.step(x, y, where="post", color=C[i], linewidth=2, label=f"{bucket} (n={len(s)})")
        ax.text(x[-1] + 0.15, y[-1], bucket, color=TEXT, fontsize=9, va="center")
    ax.set_xlabel("WNBA seasons played")
    ax.set_ylabel("Share of draftees still in the league")
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("WNBA survival by draft slot (Kaplan–Meier)", loc="left", color=TEXT, fontsize=12)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_survival_by_pick.png")
    plt.close(fig)

    print("\n[fig2] 데뷔조차 못한 비율(yrs=0):")
    print(d.groupby("pick_bucket", observed=True).yrs.apply(lambda s: f"{(s == 0).mean():.0%}").to_string())


# ---------------------------------------------------------------------------
def fig3(t):
    """대학 PER+ vs WNBA WS/40 (WNBA 40경기 이상)"""
    d = t[t[M].notna() & (t.wnba_G >= MIN_WNBA_G) & t.wnba_WS40.notna()]
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (g, lab) in enumerate([("1", "Round 1"), ("2", "Round 2"), ("3+", "Round 3+")]):
        s = d[d.round_grp == g]
        ax.scatter(s[M], s.wnba_WS40, s=24, color=C[i], alpha=0.8,
                   edgecolor="white", linewidth=0.8, label=lab, zorder=3)
    # 상위 몇 명만 이름 표시
    for _, r in d.nlargest(6, "wnba_WS40").iterrows():
        ax.annotate(r.player, (r[M], r.wnba_WS40), xytext=(4, 3),
                    textcoords="offset points", fontsize=8, color=TEXT)
    ax.axhline(0, color=TEXT2, linewidth=1)
    ax.set_xlabel("Final college season PER+ (schedule-adjusted)")
    ax.set_ylabel(f"WNBA career Win Shares per 40 min (min. {MIN_WNBA_G} games)")
    ax.set_title("Does college production carry over to the WNBA?", loc="left", color=TEXT, fontsize=12)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_college_vs_pro.png")
    plt.close(fig)

    print(f"\n[fig3] n={len(d)}")
    print(f"  Spearman(대학 PER+, WS/40) = {d[[M,'wnba_WS40']].corr(method='spearman').iloc[0,1]:.2f}")
    print(f"  Spearman(픽, WS/40)         = {d[['pick','wnba_WS40']].corr(method='spearman').iloc[0,1]:.2f}")

    # 회귀: WS/40 ~ log(픽) + 대학 PER+ + 키 + 나이  (픽을 통제해도 대학 성적이 남는가)
    r = d.dropna(subset=["height_in", "draft_age"])
    X = np.column_stack([np.ones(len(r)), np.log(r.pick), (r[M] - 200) / 50,
                         (r.height_in - 72) / 3, r.draft_age - 22])
    y = r.wnba_WS40.values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    names = ["절편", "log(픽)", "대학 PER+ (+50당)", "키 (+3인치당)", "나이 (+1살당)"]
    print(f"\n  OLS: WS/40 ~ log(픽) + PER+ + 키 + 나이   (n={len(r)})")
    for n, b, s in zip(names, beta, se):
        print(f"    {n:<18} {b:+.4f}  (SE {s:.4f}, t={b/s:+.2f})")


def main():
    t = build()
    choose_k(t)
    t.to_csv(OUT / "analysis_table.csv", index=False)
    fig1(t)
    fig2(t)
    fig3(t)
    print("\n→ out/ 에 analysis_table.csv 와 그림 3개 저장됨")


if __name__ == "__main__":
    main()
