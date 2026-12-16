#!/usr/bin/env python3
"""
언드래프티를 NCAA 데이터의 대학 마지막 시즌과 매칭한다 (드래프티와 같은 규칙).

순서:
    python scrape_bref.py undrafted     # out/undrafted_bref.csv
    python match_undrafted.py           # out/undrafted_college.csv
    python export_web_data.py           # site/data/undrafted.json

draft_top3_analysis.py 가 이미 만든 out/player_seasons.csv 를 그대로 쓰므로 game_box를 다시 계산하지 않는다.
첫 WNBA 시즌을 '드래프트 연도' 자리에 넣어서, 그 시즌 이전의 마지막 대학 시즌을 찾는다.
"""
import pandas as pd

import draft_top3_analysis as A

OUT = A.OUT


def main():
    uf, pf = OUT / "undrafted_bref.csv", OUT / "player_seasons.csv"
    if not uf.exists():
        print("out/undrafted_bref.csv 없음 → 먼저 'python scrape_bref.py undrafted'")
        return
    if not pf.exists():
        print("out/player_seasons.csv 없음 → 먼저 'python draft_top3_analysis.py'")
        return
    ps = pd.read_csv(pf)
    if "qualified" in ps.columns:
        ps["qualified"] = ps.qualified.astype(str).str.lower().isin(["true", "1"])
    u = pd.read_csv(uf)
    u = u[u.entry_year.notna()].reset_index(drop=True)
    entries = [(int(r.entry_year), -(i + 1), r.player,
                r.college if isinstance(r.college, str) and r.college.strip() else None)
               for i, r in enumerate(u.itertuples())]
    # 언드래프티는 대학 졸업 후 해외에서 몇 년 뛰다 오는 경우가 많아 창을 12년으로 넓히고,
    # 결혼 후 성 변경용 '이름(first name)+학교' 단계는 끔 (같은 학교 후배와 잘못 붙는 일이 생김)
    m = A.match_picks(ps, entries, window_years=12, first_name_step=False)
    # 안전장치: WNBA 첫 시즌 뒤에도 대학에서 뛴 기록이 있으면 다른 사람 → 매칭 취소
    last_season = ps.groupby("athlete_id").season.max()
    bad = m.athlete_id.notna() & (m.athlete_id.map(last_season) > m.draft_year)
    if bad.any():
        print(f"WNBA 데뷔 뒤에도 대학 기록이 있어 취소한 매칭 {int(bad.sum())}명: {list(m.loc[bad, 'player'])}")
        m.loc[bad, ["athlete_id", "method"]] = [None, "NOT_FOUND(after_entry)"]
    s = A.summarize_picks(m, ps)
    s["player_url"] = u.player_url.values
    s.to_csv(OUT / "undrafted_college.csv", index=False)
    print(f"언드래프티 {len(u)}명 → 매칭 방법별 인원:")
    print(m.method.value_counts().to_string())
    # NOT_FOUND 대부분은 대학 시즌이 2014년 이전이라 데이터에 없는 경우 (예: 2010년 졸업 후 2017년 데뷔)
    chk = m[~m.method.isin(["name+school", "non-NCAA", "before_data"])]
    if len(chk):
        print("\n[확인이 필요한 행]")
        print(chk[["draft_year", "player", "college", "athlete_id", "method", "note"]].to_string(index=False))
    print("→ out/undrafted_college.csv")


if __name__ == "__main__":
    main()
