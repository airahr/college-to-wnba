#!/usr/bin/env python3
"""
NCAA Women's Basketball 데이터셋 구조 파악 스크립트.

사용법:
    pip install pandas pyarrow python-docx
    python inspect_data.py "/path/to/Basketball Data Files"

결과는 터미널에 출력되고, 같은 내용이 data_report.md 로도 저장된다.
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

MAX_ROWS_FULL = 300_000      # 이보다 크면 앞부분 일부만 읽어서 통계 계산
SAMPLE_ROWS = 300_000
EXAMPLE_VALUES = 3

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 40)

out_lines = []


def emit(s=""):
    print(s)
    out_lines.append(str(s))


def load_table(folder: Path, name: str):
    """parquet 우선, 없으면 csv. (df, 전체 행 수, 샘플 여부) 반환."""
    pq_path = folder / f"{name}.parquet"
    if pq_path.exists():
        pf = pq.ParquetFile(pq_path)
        n_rows = pf.metadata.num_rows
        if n_rows <= MAX_ROWS_FULL:
            return pf.read().to_pandas(), n_rows, False
        batches = []
        got = 0
        for b in pf.iter_batches(batch_size=50_000):
            batches.append(b.to_pandas())
            got += len(batches[-1])
            if got >= SAMPLE_ROWS:
                break
        return pd.concat(batches, ignore_index=True), n_rows, True

    csv_path = folder / f"{name}.csv"
    df = pd.read_csv(csv_path, nrows=SAMPLE_ROWS + 1, low_memory=False)
    sampled = len(df) > SAMPLE_ROWS
    if sampled:
        df = df.iloc[:SAMPLE_ROWS]
        with open(csv_path, "rb") as f:
            n_rows = sum(1 for _ in f) - 1
    else:
        n_rows = len(df)
    return df, n_rows, sampled


def describe_table(name: str, df: pd.DataFrame, n_rows: int, sampled: bool):
    emit(f"\n## {name}")
    note = f" (통계는 앞 {len(df):,}행 기준)" if sampled else ""
    emit(f"- 행: {n_rows:,} / 열: {df.shape[1]}{note}\n")

    rows = []
    for col in df.columns:
        s = df[col]
        nonnull = s.dropna()
        try:
            nuniq = nonnull.nunique()
        except TypeError:  # list/dict 등 해시 불가능한 값
            nuniq = -1
        examples = ", ".join(str(v)[:25] for v in nonnull.unique()[:EXAMPLE_VALUES]) if nuniq != -1 else str(nonnull.iloc[0])[:40] if len(nonnull) else ""
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "null%": round(100 * s.isna().mean(), 1),
            "n_unique": nuniq,
            "examples": examples,
        })
    info = pd.DataFrame(rows)
    emit("```")
    emit(info.to_string(index=False))
    emit("```")

    num = df.select_dtypes("number")
    if not num.empty:
        emit("\n숫자형 요약:")
        emit("```")
        emit(num.describe().T[["mean", "std", "min", "50%", "max"]].round(2).to_string())
        emit("```")

    emit("\n처음 3행:")
    emit("```")
    emit(df.head(3).T.to_string())
    emit("```")


def key_overlap(columns_by_table: dict):
    """여러 테이블에 공통으로 있는 컬럼 = join key 후보."""
    emit("\n## 테이블 간 공통 컬럼 (join key 후보)")
    from collections import defaultdict
    where = defaultdict(list)
    for t, cols in columns_by_table.items():
        for c in cols:
            where[c].append(t)
    shared = {c: ts for c, ts in where.items() if len(ts) >= 2}
    id_like = {c: ts for c, ts in shared.items() if "id" in c.lower()}
    emit("\nID 계열:")
    for c, ts in sorted(id_like.items(), key=lambda x: -len(x[1])):
        emit(f"- {c}: {', '.join(ts)}")
    emit(f"\n기타 공통 컬럼 수: {len(shared) - len(id_like)}")


def dump_dictionary(folder: Path):
    docs = list(folder.glob("*.docx"))
    if not docs:
        return
    try:
        import docx
    except ImportError:
        emit("\n(python-docx 미설치 — 데이터 사전 docx는 건너뜀)")
        return
    for p in docs:
        emit(f"\n## 데이터 사전: {p.name}")
        d = docx.Document(p)
        for para in d.paragraphs:
            if para.text.strip():
                emit(para.text.strip())
        for ti, table in enumerate(d.tables):
            emit(f"\n[표 {ti + 1}]")
            for r in table.rows:
                emit(" | ".join(c.text.strip() for c in r.cells))


def main():
    _here = Path(__file__).resolve().parent
    root = _here.parent if _here.name == "scripts" else _here
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data"
    names = sorted({p.stem for p in folder.iterdir() if p.suffix in (".csv", ".parquet")})
    if not names:
        sys.exit(f"{folder} 에 csv/parquet 파일이 없음")

    emit(f"# 데이터 구조 리포트: {folder.resolve().name}")
    emit(f"테이블: {', '.join(names)}")

    columns_by_table = {}
    for name in names:
        try:
            df, n_rows, sampled = load_table(folder, name)
        except Exception as e:
            emit(f"\n## {name}\n읽기 실패: {e}")
            continue
        columns_by_table[name] = list(df.columns)
        describe_table(name, df, n_rows, sampled)

    key_overlap(columns_by_table)
    dump_dictionary(folder)

    (root / "out").mkdir(exist_ok=True)
    report = root / "out" / "data_report.md"
    report.write_text("\n".join(out_lines), encoding="utf-8")
    print(f"\n→ {report.resolve()} 에 저장됨")


if __name__ == "__main__":
    main()
