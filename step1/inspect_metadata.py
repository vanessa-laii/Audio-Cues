"""Stage 1. Print the real schema, so schema.json is filled from evidence.

    python -m step1.inspect_metadata data/raw/<file>
"""
import sys

from step1.metadata import load_table


def main(path):
    df = load_table(path)
    print(f"{len(df):,} rows")
    for c in df.columns:
        s = df[c]
        line = f"\n{c}  [{s.dtype}]  nulls={s.isna().sum():,}"
        values = s.dropna().astype(str)
        if values.nunique() <= 40:
            print(line, "\n ", values.value_counts().to_dict())
        else:
            print(line, "\n  examples:", [v[:100] for v in values.head(3)])
            if s.dtype.kind in "if":
                print("  quantiles:", s.quantile([0, .01, .5, .99, 1]).tolist())


if __name__ == "__main__":
    main(sys.argv[1])
