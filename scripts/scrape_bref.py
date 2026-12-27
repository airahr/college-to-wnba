#!/usr/bin/env python3
"""
Basketball Reference에서 WNBA 드래프트 전체 명단(전 라운드) + 선수 프로필(키, 생년월일, 포지션)을 수집.

사용법:
    pip install requests beautifulsoup4 pandas lxml
    python scrape_bref.py                # 2014~2026 드래프트
    python scrape_bref.py 2010 2026      # 범위 지정
    python scrape_bref.py rookie         # 캐시된 선수 페이지에서 루키 시즌 기록만 추출 (out/rookie_bref.csv)
    python scrape_bref.py league         # WNBA 시즌별 전체 선수 per-game 기록 (out/wnba_league.csv)
    python scrape_bref.py history 2003 2013   # 예전 드래프트 명단만 (선수 페이지 없이, out/draft_history.csv)
    python scrape_bref.py bio            # 캐시된 선수 페이지에서 출생지·국가 코드 (out/bio_bref.csv)
    python scrape_bref.py undrafted      # 2014~2026 시즌에 뛴 언드래프티 (out/undrafted_bref.csv, 'league'를 먼저 돌려야 함)
    python scrape_bref.py standings      # 2013~2026 시즌 팀 성적(승률) (out/standings.csv)

출력:
    out/draft_bref.csv     드래프트 연도, 픽, 라운드, 이름, 학교, WNBA 커리어 요약(Yrs, G, MP, WS, WS/40), 선수 URL
    out/players_bref.csv   선수별 키(inch), 생년월일, 포지션, 드래프트 당시 나이

- Sports Reference는 분당 20회 정도까지만 허용하므로 요청 사이에 3.5초씩 쉰다.
  (드래프트 13개 + 선수 ~450명 ≈ 30분. 한 번 받은 페이지는 cache/ 에 저장돼서 다시 돌리면 바로 끝남)
- 중간에 끊겨도 다시 실행하면 캐시된 것부터 이어서 진행한다.
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

BASE = "https://www.basketball-reference.com"
# 스크립트가 scripts/ 폴더 안에 있든 프로젝트 맨 위에 있든, 경로는 프로젝트 폴더 기준
_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "scripts" else _HERE
CACHE = ROOT / "cache"
OUT = ROOT / "out"
DELAY = 3.5
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                         "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}

_last = [0.0]


def get(url: str) -> str:
    """캐시 우선, 없으면 요청 (rate limit 준수, 429면 대기 후 재시도)."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / (re.sub(r"[^A-Za-z0-9]+", "_", url.replace(BASE, "")).strip("_") + ".html")
    if f.exists():
        return f.read_text(encoding="utf-8")
    for attempt in range(4):
        wait = DELAY - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        r = requests.get(url, headers=HEADERS, timeout=30)
        _last[0] = time.time()
        if r.status_code == 429:
            print("  429 (요청 과다) → 60초 대기")
            time.sleep(60)
            continue
        if r.status_code == 404:
            return ""
        r.raise_for_status()
        r.encoding = "utf-8"
        f.write_text(r.text, encoding="utf-8")
        return r.text
    raise RuntimeError(f"요청 실패: {url}")


def all_tables(html: str):
    """Sports Reference는 일부 표를 HTML 주석 안에 숨겨두므로 주석까지 펼쳐서 파싱."""
    soup = BeautifulSoup(html, "lxml")
    for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
        if "<table" in c:
            c.replace_with(BeautifulSoup(c, "lxml"))
    return soup


def to_num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 드래프트 페이지
# ---------------------------------------------------------------------------
def parse_draft(year: int) -> pd.DataFrame:
    html = get(f"{BASE}/wnba/draft/{year}.html")
    soup = all_tables(html)
    # 'Player' 헤더가 있는 첫 번째 표
    table = None
    for t in soup.find_all("table"):
        if t.find(["th", "td"], attrs={"data-stat": re.compile("player")}):
            table = t
            break
    if table is None:
        print(f"  {year}: 드래프트 표를 못 찾음")
        return pd.DataFrame()

    rows = []
    rnd = 1
    saw_round = False
    for tr in table.find("tbody").find_all("tr"):
        cls = tr.get("class") or []
        if "thead" in cls or "over_header" in cls:     # 라운드 구분용 반복 헤더 ("Round 2", "Round 3")
            m = re.search(r"Round\s+(\d+)", tr.get_text(" ", strip=True))
            if m:
                rnd, saw_round = int(m.group(1)), True
            continue
        cells = {c.get("data-stat"): c for c in tr.find_all(["th", "td"]) if c.get("data-stat")}
        if not cells:
            continue
        rec = {k: c.get_text(strip=True) for k, c in cells.items()}
        pcell = next((c for k, c in cells.items() if "player" in k), None)
        if pcell is None or not pcell.get_text(strip=True):
            continue
        a = pcell.find("a")
        rec["player_url"] = BASE + a["href"] if a else None
        rec["player"] = pcell.get_text(strip=True)
        rec["draft_year"] = year
        rec["_rnd"] = rnd
        rows.append(rec)

    df = pd.DataFrame(rows)

    # data-stat 이름이 페이지마다 조금씩 달라도 되도록 이름으로 찾아서 표준 컬럼 생성
    def pick_col(*keys):
        for k in keys:
            for c in df.columns:
                if c == k:
                    return c
        for k in keys:
            for c in df.columns:
                if k in c:
                    return c
        return None

    std = {
        "pick": pick_col("pick_overall", "pick"),
        "team": pick_col("team_id", "team"),
        "college": pick_col("college_name", "college"),
        "former": pick_col("former", "country", "birth_country"),
        "yrs": pick_col("seasons", "years", "yrs"),
        "wnba_G": pick_col("g"),
        "wnba_MPG": pick_col("mp_per_g"),
        "wnba_PPG": pick_col("pts_per_g"),
        "wnba_WS": pick_col("ws"),
        "wnba_WS40": pick_col("ws_per_40", "ws_per"),
    }
    out = pd.DataFrame({"draft_year": df.draft_year, "player": df.player,
                        "player_url": df.player_url})
    for new, old in std.items():
        out[new] = df[old] if old else None
    for c in ["pick", "yrs", "wnba_G", "wnba_MPG", "wnba_PPG", "wnba_WS", "wnba_WS40"]:
        out[c] = out[c].map(to_num)
    out["yrs"] = out["yrs"].fillna(0)

    # 라운드: 페이지의 "Round N" 구분 행을 그대로 따른다. 라운드 크기는 해마다 다르고(12–15픽) 몰수된 픽도 있어서
    # 픽 번호로 나눠 계산하면 틀린다 (2021·2022는 12/12/12, 2025는 12/13/13, 2026은 15/15/15).
    # 구분 행이 없는 페이지에서만 예전 방식(픽 번호가 다시 작아지면 새 라운드, 아니면 팀 수로 나눔)을 쓴다.
    mono = out["pick"].is_monotonic_increasing
    if saw_round:
        out["round"] = pd.array(df["_rnd"].tolist(), dtype="Int64")
    elif mono:
        n_first = out["team"].nunique()
        out["round"] = ((out["pick"] - 1) // max(n_first, 1) + 1).astype("Int64")
    else:
        r, rounds, prev = 1, [], 0
        for p in out["pick"]:
            if p is not None and p < prev:
                r += 1
            rounds.append(r)
            prev = p or prev
        out["round"] = rounds
    if not mono:
        out["pick"] = range(1, len(out) + 1)

    unknown = [k for k, v in std.items() if v is None]
    if unknown:
        print(f"  {year}: 못 찾은 컬럼 {unknown} — 원본 컬럼: {list(df.columns)}")
    return out


# ---------------------------------------------------------------------------
# 선수 페이지 (키, 생년월일, 포지션)
# ---------------------------------------------------------------------------
def parse_player(url: str) -> dict:
    html = get(url)
    if not html:
        return {}
    soup = BeautifulSoup(html, "lxml")
    meta = soup.find(id="meta")
    text = meta.get_text(" ", strip=True) if meta else ""
    rec = {"player_url": url}

    m = re.search(r"Position:\s*([A-Za-z\- ]+?)(?:\s+▪|\s+Shoots|\s+\d-\d|$)", text)
    rec["position"] = m.group(1).strip() if m else None

    m = re.search(r"\b(\d)-(\d{1,2})\b", text)           # 예: 6-4
    rec["height_in"] = int(m.group(1)) * 12 + int(m.group(2)) if m else None
    m = re.search(r"\((\d{3})\s*cm", text)
    rec["height_cm"] = int(m.group(1)) if m else None
    if rec["height_in"] is None and rec["height_cm"]:
        rec["height_in"] = round(rec["height_cm"] / 2.54)

    b = soup.find(id="necro-birth")
    rec["birth_date"] = b.get("data-birth") if b else None
    return rec


def main():
    y0, y1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (2014, 2026)
    OUT.mkdir(exist_ok=True)

    drafts = []
    for y in range(y0, y1 + 1):
        print(f"드래프트 {y}...")
        d = parse_draft(y)
        print(f"  {len(d)}명")
        drafts.append(d)
    draft = pd.concat(drafts, ignore_index=True)
    draft.to_csv(OUT / "draft_bref.csv", index=False)
    print(f"→ out/draft_bref.csv ({len(draft)}명)")

    urls = draft.player_url.dropna().unique()
    print(f"\n선수 페이지 {len(urls)}개 (캐시 안 된 것만 요청, 약 {DELAY:.1f}초/명)...")
    players = []
    for i, u in enumerate(urls, 1):
        players.append(parse_player(u))
        if i % 25 == 0:
            print(f"  {i}/{len(urls)}")
    pl = pd.DataFrame(players)
    pl = pl.merge(draft[["player_url", "draft_year"]].drop_duplicates("player_url"), on="player_url")
    # 드래프트 당시 나이 (WNBA 드래프트는 매년 4월 → 4월 15일 기준)
    bd = pd.to_datetime(pl.birth_date, errors="coerce")
    ref = pd.to_datetime(pl.draft_year.astype(str) + "-04-15")
    pl["draft_age"] = ((ref - bd).dt.days / 365.25).round(2)
    pl = pl.drop(columns="draft_year")
    pl.to_csv(OUT / "players_bref.csv", index=False)

    print("→ out/players_bref.csv")
    print("\n키/생일/포지션이 비어 있는 비율:")
    print(pl[["height_in", "birth_date", "position"]].isna().mean().round(3).to_string())
    print("\n샘플:")
    print(draft.merge(pl, on="player_url", how="left")
          [["draft_year", "pick", "round", "player", "college", "yrs", "wnba_WS", "height_in", "position", "draft_age"]]
          .head(8).to_string(index=False))


# ---------------------------------------------------------------------------
# 루키 시즌 (선수 페이지의 per-game 표 첫 시즌) — 캐시된 페이지만 사용
# ---------------------------------------------------------------------------
ROOKIE_STATS = {
    "g": "G", "mp_per_g": "MPG", "pts_per_g": "PPG", "trb_per_g": "RPG", "ast_per_g": "APG",
    "stl_per_g": "SPG", "blk_per_g": "BPG", "fg_pct": "FG%", "fg3_pct": "3P%", "ft_pct": "FT%",
    # 시도 수 (시도 수 보정용)
    "fg_per_g": "FGM_pg", "fga_per_g": "FGA_pg", "fg3_per_g": "3PM_pg", "fg3a_per_g": "3PA_pg",
    "ft_per_g": "FTM_pg", "fta_per_g": "FTA_pg",
}


def parse_rookie(url: str) -> dict:
    """선수 페이지 per-game 표에서 첫 시즌(루키) 기록 + 마지막으로 뛴 시즌(현역 여부 판단용)."""
    html = get(url)
    if not html:
        return {}
    soup = all_tables(html)
    for t in soup.find_all("table"):
        if not t.find(attrs={"data-stat": "pts_per_g"}) or not t.find("tbody"):
            continue
        tid = (t.get("id") or "").lower()
        if any(w in tid for w in ("college", "ncaa", "cbb")):     # 선수 페이지에 같이 붙는 대학 기록 표는 건너뜀
            continue
        rec, last = None, None
        for tr in t.find("tbody").find_all("tr"):
            if "thead" in (tr.get("class") or []):
                continue
            cells = {c.get("data-stat"): c.get_text(strip=True) for c in tr.find_all(["th", "td"])}
            season = next((cells[k] for k in ("year_id", "season", "year") if cells.get(k)), None)
            if not season or not re.match(r"^\d{4}", season):
                continue
            yr = int(season[:4])
            last = yr if last is None else max(last, yr)
            tm = cells.get("team_id") or cells.get("team")
            if rec is None:      # 첫 시즌 = 루키 시즌 (시즌 중 이적이면 첫 줄이 합계 TOT: 기록은 합계, 팀은 다음 줄의 실제 팀)
                rec = {"player_url": url, "rookie_season": yr, "rookie_team": None if tm in ("TOT", "2TM", "3TM", "4TM") else tm}
                for k, v in ROOKIE_STATS.items():
                    rec["rookie_" + v] = to_num(cells.get(k, ""))
            elif rec["rookie_team"] is None and yr == rec["rookie_season"] and tm not in ("TOT", "2TM", "3TM", "4TM"):
                rec["rookie_team"] = tm
        if rec:
            rec["rookie_last_season"] = last
            return rec
        break
    return {}


def rookie_main():
    draft = pd.read_csv(OUT / "draft_bref.csv")
    urls = draft.player_url.dropna().unique()
    rows = [r for r in (parse_rookie(u) for u in urls) if r]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rookie_bref.csv", index=False)
    print(f"→ out/rookie_bref.csv ({len(df)}명 / 선수 페이지 {len(urls)}개)")
    if len(df):
        print(df.head(5).to_string(index=False))


# ---------------------------------------------------------------------------
# WNBA 리그 전체 선수 시즌 기록 (σ 정규화와 시도 수 보정의 기준 분포)
# ---------------------------------------------------------------------------
def parse_league(year: int) -> pd.DataFrame:
    html = get(f"{BASE}/wnba/years/{year}_per_game.html")
    if not html:
        print(f"  {year}: 페이지 없음")
        return pd.DataFrame()
    soup = all_tables(html)
    table = next((t for t in soup.find_all("table") if t.find(attrs={"data-stat": "pts_per_g"}) and t.find("tbody")), None)
    if table is None:
        print(f"  {year}: per-game 표를 못 찾음")
        return pd.DataFrame()
    rows = []
    for tr in table.find("tbody").find_all("tr"):
        if "thead" in (tr.get("class") or []):
            continue
        cells = {c.get("data-stat"): c.get_text(strip=True) for c in tr.find_all(["th", "td"]) if c.get("data-stat")}
        name = cells.get("player") or cells.get("name_display")
        if not name or name == "Player":
            continue
        rec = {"season": year, "player": name, "team": cells.get("team_id") or cells.get("team")}
        for k, v in ROOKIE_STATS.items():
            rec[v] = to_num(cells.get(k, ""))
        rows.append(rec)
    df = pd.DataFrame(rows)
    # 시즌 중 이적한 선수는 합계 행(TOT/2TM 등)만 남김
    if len(df) and "team" in df:
        tot = df.team.isin(["TOT", "2TM", "3TM", "4TM"])
        multi = df[tot].player.unique()
        df = pd.concat([df[~df.player.isin(multi)], df[tot]], ignore_index=True)
    return df


def league_main(y0=2014, y1=2026):
    frames = []
    for y in range(y0, y1 + 1):
        d = parse_league(y)
        print(f"WNBA {y}: {len(d)}명")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "wnba_league.csv", index=False)
    print(f"→ out/wnba_league.csv ({len(df)}행)")
    missing = [c for c in ["MPG", "FGA_pg", "3PA_pg", "FTA_pg", "PPG"] if c not in df or df[c].isna().all()]
    if missing:
        print(f"! 비어 있는 컬럼: {missing} — 페이지 구조가 다를 수 있으니 이 메시지를 알려주세요")


def parse_bio(url: str) -> dict:
    """선수 페이지의 출생지: 'in Paris, France' 와 국기 아이콘 클래스(f-fr → fr)."""
    html = get(url)
    if not html:
        return {}
    soup = BeautifulSoup(html, "lxml")
    meta = soup.find(id="meta") or soup
    bp = meta.find(attrs={"itemprop": "birthPlace"})
    place = re.sub(r"^in\s+", "", bp.get_text(" ", strip=True).replace("\xa0", " ")) if bp else None
    flag = meta.find("span", class_=re.compile(r"^f-i$"))
    cc = None
    if flag:
        cc = next((c[2:] for c in flag.get("class", []) if c.startswith("f-") and c != "f-i"), None)
    return {"player_url": url, "birth_place": place, "birth_country": cc}


def bio_main():
    draft = pd.read_csv(OUT / "draft_bref.csv")
    urls = draft.player_url.dropna().unique()
    rows = [r for r in (parse_bio(u) for u in urls) if r]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bio_bref.csv", index=False)
    print(f"→ out/bio_bref.csv ({len(df)}명, 국가 코드 있음 {df.birth_country.notna().sum()}명)")
    print(df.birth_country.value_counts().head(12).to_string())


def league_players(year: int):
    """시즌 per-game 페이지(캐시)에서 (선수 URL, 이름)."""
    html = get(f"{BASE}/wnba/years/{year}_per_game.html")
    if not html:
        return []
    soup = all_tables(html)
    out = []
    for t in soup.find_all("table"):
        if not t.find(attrs={"data-stat": "pts_per_g"}) or not t.find("tbody"):
            continue
        for tr in t.find("tbody").find_all("tr"):
            c = tr.find(attrs={"data-stat": re.compile("player|name_display")})
            a = c.find("a") if c else None
            if a and a.get("href"):
                out.append((BASE + a["href"], a.get_text(strip=True)))
        break
    return out


def parse_career(url: str) -> dict:
    """선수 페이지: 드래프트 여부, 대학, WNBA 커리어 합계(시즌 수, 경기, 분, WS, WS/40), 첫 팀."""
    html = get(url)
    if not html:
        return {}
    soup = all_tables(html)
    meta = soup.find(id="meta")
    text = meta.get_text(" ", strip=True) if meta else ""
    rec = {"player_url": url, "drafted": ("Draft:" in text and "Draft" in text.split("Draft:", 1)[1][:200])}
    h1 = meta.find("h1") if meta else None
    rec["player"] = h1.get_text(" ", strip=True) if h1 else None
    rec["college"] = None
    if meta:
        for p in meta.find_all("p"):
            s = p.get_text(" ", strip=True)
            if s.startswith("College:") or s.startswith("Colleges:"):
                rec["college"] = re.sub(r"^Colleges?:\s*", "", s).split(",")[-1].strip() or None   # 여러 학교면 마지막 학교
    pg = adv = None
    for t in soup.find_all("table"):
        tid = (t.get("id") or "").lower()
        if any(w in tid for w in ("college", "ncaa", "cbb", "playoff")):
            continue
        if pg is None and t.find(attrs={"data-stat": "pts_per_g"}) and t.find("tbody"):
            pg = t
        if adv is None and t.find(attrs={"data-stat": "ws"}) and t.find("tbody"):
            adv = t
    seasons, first_team = set(), None
    if pg:
        for tr in pg.find("tbody").find_all("tr"):
            cells = {c.get("data-stat"): c.get_text(strip=True) for c in tr.find_all(["th", "td"])}
            s = next((cells[k] for k in ("year_id", "season", "year") if cells.get(k)), None)
            if s and re.match(r"^\d{4}", s):
                seasons.add(int(s[:4]))
                tm = cells.get("team_id") or cells.get("team")
                if first_team is None and tm not in ("TOT", "2TM", "3TM", "4TM"):      # 이적 시즌 합계 줄(TOT)은 건너뛰고 실제 첫 팀
                    first_team = tm
        foot = pg.find("tfoot")
        fr = foot.find("tr") if foot else None
        fc = {c.get("data-stat"): c.get_text(strip=True) for c in fr.find_all(["th", "td"])} if fr else {}
        rec["wnba_G"], rec["wnba_MPG"], rec["wnba_PPG"] = to_num(fc.get("g", "")), to_num(fc.get("mp_per_g", "")), to_num(fc.get("pts_per_g", ""))
    if adv:
        foot = adv.find("tfoot")
        fr = foot.find("tr") if foot else None
        fc = {c.get("data-stat"): c.get_text(strip=True) for c in fr.find_all(["th", "td"])} if fr else {}
        rec["wnba_WS"] = to_num(fc.get("ws", ""))
        rec["wnba_WS40"] = to_num(fc.get("ws_per_40", "") or fc.get("ws_per_48", ""))
    rec["yrs"] = len(seasons)
    rec["entry_year"] = min(seasons) if seasons else None
    rec["team"] = first_team
    return rec


def undrafted_main(y0=2014, y1=2026):
    """언드래프티: 2014~2026 리그 기록에 있는데 드래프트 명단(2003~2026)에 없는 선수 → 선수 페이지로 확인."""
    known = set(pd.read_csv(OUT / "draft_bref.csv").player_url.dropna())
    if (OUT / "draft_history.csv").exists():
        known |= set(pd.read_csv(OUT / "draft_history.csv").player_url.dropna())
    cand = {}
    for y in range(y0, y1 + 1):
        for u, n in league_players(y):
            if u not in known:
                cand.setdefault(u, n)
    print(f"드래프트 명단에 없는 선수 {len(cand)}명 → 선수 페이지 확인 (캐시 안 된 것만 {DELAY:.1f}초씩)")
    rows = []
    for i, (u, n) in enumerate(cand.items(), 1):
        r = parse_career(u)
        if i % 25 == 0:
            print(f"  {i}/{len(cand)}")
        if not r or r["drafted"] or not r.get("entry_year") or r["entry_year"] < y0:
            continue
        r["player"] = r.get("player") or n
        r.update(parse_player(u))
        r.update({k: v for k, v in parse_bio(u).items() if k != "player_url"})
        rk = parse_rookie(u)
        r.update({k: v for k, v in rk.items() if k != "player_url"})
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        bd = pd.to_datetime(df.birth_date, errors="coerce")
        df["entry_age"] = ((pd.to_datetime(df.entry_year.astype(int).astype(str) + "-05-15") - bd).dt.days / 365.25).round(2)
    df.to_csv(OUT / "undrafted_bref.csv", index=False)
    print(f"→ out/undrafted_bref.csv (언드래프티 {len(df)}명, 대학 있음 {df.college.notna().sum() if len(df) else 0}명)")
    if len(df):
        print(df.sort_values("wnba_WS", ascending=False)[["player", "college", "entry_year", "yrs", "wnba_WS"]].head(10).to_string(index=False))


def parse_standings(year: int) -> list:
    """시즌 페이지의 순위표: 팀, 승, 패, 승률. 플레이오프 표시(*)는 지움."""
    html = get(f"{BASE}/wnba/years/{year}.html")
    if not html:
        return []
    soup = all_tables(html)
    rows, seen = [], set()
    for t in soup.find_all("table"):
        if not t.find(attrs={"data-stat": re.compile("win_loss_pct|win_pct")}):
            continue
        for tr in t.find_all("tr"):
            a = tr.find("a", href=re.compile(r"/wnba/teams/"))
            if not a:
                continue
            cells = {c.get("data-stat"): c.get_text(strip=True) for c in tr.find_all(["th", "td"])}
            team = a.get_text(strip=True).replace("*", "").strip()
            w, l = to_num(cells.get("wins", "")), to_num(cells.get("losses", ""))
            pct = to_num(cells.get("win_loss_pct", "") or cells.get("win_pct", ""))
            if team in seen or w is None:
                continue
            seen.add(team)
            rows.append({"season": year, "team": team, "W": w, "L": l,
                         "pct": pct if pct is not None else (w / (w + l) if w is not None and l else None)})
    return rows


def standings_main(y0=2013, y1=2026):
    rows = []
    for y in range(y0, y1 + 1):
        r = parse_standings(y)
        print(f"{y}: {len(r)}팀")
        rows += r
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "standings.csv", index=False)
    print(f"→ out/standings.csv ({len(df)}행)")


def history_main(y0=2003, y1=2013):
    """생존 그래프용: 드래프트 페이지만 받아서 픽, 라운드, WNBA 시즌 수만 저장 (선수 페이지는 안 받음)."""
    OUT.mkdir(exist_ok=True)
    frames = []
    for y in range(y0, y1 + 1):
        d = parse_draft(y)
        print(f"드래프트 {y}: {len(d)}명")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "draft_history.csv", index=False)
    print(f"→ out/draft_history.csv ({len(df)}명)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "standings":
        standings_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "undrafted":
        undrafted_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "bio":
        bio_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "history":
        a = [int(x) for x in sys.argv[2:4] if x.isdigit()]
        history_main(*(a if len(a) == 2 else []))
    elif len(sys.argv) > 1 and sys.argv[1] == "rookie":
        rookie_main()          # python scrape_bref.py rookie  (캐시된 페이지에서 루키 시즌만 추출)
    elif len(sys.argv) > 1 and sys.argv[1] == "league":
        league_main()          # python scrape_bref.py league  (WNBA 시즌별 전체 선수 기록, 13페이지)
    else:
        main()
