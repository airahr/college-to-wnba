# From College to the WNBA

An interactive look at how NCAA women's basketball players turn into WNBA careers: who gets drafted, where they come from, how long they last, and whether their college numbers carry over.

**Live site:** https://airahr.github.io/college-to-wnba/

Built for the Big Ten Academic Alliance (BTAA) Data Visualization Championship, Love Data Week 2027.

## What's inside

The page opens with three headline numbers and then runs in three chapters.

**1. Getting drafted**

- *Where draftees come from, and where they end up*: conference and school to draft round to career length, with drill-down and filters
- *Did earlier picks have better college production?*
- *Draft classes, year by year*: where each class sits in college production

**2. Making the league**

- *What can a team hope for at each pick?*: the mix of career outcomes in each band of picks
- *Your draft slot buys your chance*: how long careers last by pick (2003–2026), and how conference changes the odds at the same pick
- *Weak team or strong team?*: whether the drafting team's strength changes a rookie's minutes or career

**3. Playing as a pro**

- *Once on the floor, college production carries over*: college efficiency vs. WNBA value, compared by age and by height for position
- *How much do college numbers shrink in year one?*
- *Steals and busts*: career value against what each pick usually produces, undrafted players included

Click any player to open her profile in the side panel. Most charts have player or school search.

## Data

- **NCAA Women's Basketball Dataset**, provided by the BTAA championship organizers (college box scores and season stats). Not included in this repository.
- **Basketball Reference** (WNBA drafts, player pages, league stats, standings), collected with `scripts/scrape_bref.py` at a polite rate. Raw pages are cached locally and not included.
- **ESPN** team logos and **flagcdn** flags are loaded from their public CDNs at view time.

The processed JSON files the site reads are in `site/data/`.

## Rebuilding the data

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

Put the contest dataset in `data/`, then run from the project folder:

```bash
python scripts/inspect_data.py data
python scripts/draft_top3_analysis.py data
python scripts/scrape_bref.py
python scripts/scrape_bref.py history 2003 2013
python scripts/scrape_bref.py rookie
python scripts/scrape_bref.py bio
python scripts/scrape_bref.py league
python scripts/scrape_bref.py undrafted
python scripts/scrape_bref.py standings
python scripts/build_and_plot.py
python scripts/match_undrafted.py
python scripts/export_web_data.py
```

The first scrape takes about 30 minutes because requests are spaced out; later runs read from `cache/`. `inspect_data.py` only writes a report on the dataset's structure and can be skipped.

## Viewing locally

The page loads its data with `fetch`, so open it through a local server rather than as a file:

```bash
cd site
python -m http.server 8000
```

Then go to http://localhost:8000.

## Project layout

```
scripts/   data collection, matching and export
site/      index.html and the JSON it reads (site/data/)
data/      contest dataset (not tracked)
cache/     Basketball Reference page cache (not tracked)
out/       intermediate tables and figures (not tracked)
```

## Notes

Team and school names and logos are trademarks of their respective owners and are used here only to identify teams. This project is not affiliated with or endorsed by the NCAA, the WNBA, any school or team, or Basketball Reference.
