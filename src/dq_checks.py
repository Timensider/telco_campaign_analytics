"""Reusable data-quality checks for any pandas DataFrame.

Why this file exists
--------------------
When a CSV is loaded, pandas guesses each column's type. If even ONE value in a
column of numbers is not a number (a blank, "N/A", "1,234.50"), pandas reads the
whole column as text. Such columns look fine at a glance, but calculations on
them fail or give wrong results. The same happens with dates.

These functions find those columns and the values that cause the problem, on any
dataset, without knowing the data in advance.

How to use it in a notebook (from the notebooks/ folder)
--------------------------------------------------------
    import sys; sys.path.insert(0, "../src")      # let Python find this file
    from dq_checks import full_report

    res = full_report(df)           # everything at once, no column names needed

Or the single checks:
    check_types(df)                 # one row per text column, problems listed first
    all_bad_values(df)              # bad values in every column that needs it
    bad_values(df, "TotalCharges")  # bad values in one column you name
    numeric_sentinels(df)           # numbers that are often codes for "missing"
"""

# --- Imports -----------------------------------------------------------------
import warnings          # to silence pandas' date-parsing warnings (see _to_date)

import pandas as pd


# --- Settings ----------------------------------------------------------------
# Words and symbols that people and export tools often use to mean "no value".
# They are compared in lower case, so "N/A", "n/a" and "NA" all match.
# The empty string "" is in the set too, but blanks are counted separately below.
PLACEHOLDERS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", ".",
                "missing", "unknown", "#n/a", "#value!", "#div/0!"}


# --- Helper functions (the leading _ means "internal, used by the functions below")

def _clean_number(s: pd.Series) -> pd.Series:
    """Try to turn text into numbers, after removing common formatting.

    Returns a column of numbers; values that still cannot be read become NaN.
    """
    # 1) Treat everything as text and remove spaces at both ends: " 12 " -> "12".
    t = s.astype(str).str.strip()

    # 2) Remove currency signs, percent signs and any spaces inside the value:
    #    "€ 1 200" -> "1200", "15%" -> "15".
    #    [...] in a regular expression means "any one of these characters";
    #    \s means "any kind of space".
    t = t.str.replace(r"[€$£%\s]", "", regex=True)

    # 3) European / Hungarian format uses a decimal COMMA and a thousands DOT:
    #    "1.234,56" means 1234.56 and "12,5" means 12.5.
    #    The pattern finds values that end in a comma followed by digits,
    #    with only digits and dots before it (and maybe a minus sign).
    euro = t.str.contains(r"^\-?[\d.]*,\d+$", regex=True)
    #    For those values only: drop the dots, then turn the comma into a dot.
    #    .where(condition, other) keeps the value where the condition is True
    #    and uses `other` where it is False, so ~euro keeps the non-European ones.
    t = t.where(~euro, t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))

    # 4) English format uses a comma as thousands separator: "1,234.50".
    #    Remove a comma that sits between a digit and exactly three digits.
    #    (?<=\d) = "preceded by a digit", (?=\d{3}\b) = "followed by three digits
    #    and then the end of the number". Neither part is removed, only the comma.
    t = t.str.replace(r"(?<=\d),(?=\d{3}\b)", "", regex=True)

    # 5) Convert. errors="coerce" means: if a value still is not a number,
    #    put NaN there instead of stopping with an error. That is how we can
    #    count the values that fail.
    return pd.to_numeric(t, errors="coerce")


def _to_date(s: pd.Series) -> pd.Series:
    """Try to turn text into dates; values that cannot be read become NaT (missing date)."""
    # pandas warns when it has to guess the date format row by row. That is
    # exactly what we want here, so the warnings are switched off inside this block.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # format="mixed": accept different formats in the same column.
        # dayfirst=False: read 01/05/2024 as January 5 (US style). For European
        # dates check the results by eye, or change this to True.
        return pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=False)


# --- Main check ----------------------------------------------------------------

def check_types(df: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    """Check every TEXT column: hidden missing values, and what type it really is.

    threshold: the share of real (non-missing) values that must convert for the
    column to count as "numbers stored as text" or "dates stored as text".
    0.9 = at least 90%. Lower it for messier data.

    Returns one row per text column. Columns with a problem come first.
    """
    rows = []                                   # one dictionary per column, collected here

    for col in df.columns:
        s = df[col]

        # Only text columns can hide numbers or dates; number columns are skipped.
        # (pandas calls text "object" in older versions and "string" in newer ones.)
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue

        # Prepare three versions of the column:
        text = s.dropna().astype(str)           # the values as written (real NaNs removed)
        stripped = text.str.strip()             # the same values without outer spaces
        n = len(s)                              # number of rows, for the report

        # --- 1. Missing values, visible and hidden ------------------------------
        n_nan = int(s.isna().sum())             # real missing values (what isna() finds)
        n_blank = int((stripped == "").sum())   # "", " ", "   ": look filled but are empty
        # Placeholder words ("N/A", "null", "-" ...). Compare in lower case.
        # The empty string is excluded here because it is already counted as a blank.
        is_placeholder = stripped.str.lower().isin(PLACEHOLDERS) & (stripped != "")
        n_placeholder = int(is_placeholder.sum())

        # --- 2. Stray spaces ------------------------------------------------------
        # A value that changes when stripped had spaces before or after it ("Yes ").
        # Blanks are left out, because they were counted above.
        n_padded = int(((text != stripped) & (stripped != "")).sum())

        # --- 3. What the column really contains -----------------------------------
        # "Real" values = not blank and not a placeholder. Only these are tested,
        # so a few "N/A"s do not stop a column of numbers from being recognised.
        real = stripped[(stripped != "") & ~is_placeholder]

        # Share of real values that convert to a number.
        # .notna().mean() works because True counts as 1 and False as 0,
        # so the mean is the share of True values.
        share_num = _clean_number(real).notna().mean() if len(real) else 0.0
        # Dates are only tested if the column is not already numbers
        # (many numbers, e.g. 2024, could also be read as dates).
        share_date = _to_date(real).notna().mean() if len(real) and share_num < threshold else 0.0

        # --- 4. Capitalisation variants ------------------------------------------
        # Number of distinct values, minus the number after lower-casing everything.
        # "Yes", "yes", "YES" = 3 distinct values but 1 in lower case -> 2 variants.
        n_case_variants = int(real.nunique() - real.str.lower().nunique())

        # --- 5. Verdict: what the column looks like -------------------------------
        if share_num >= threshold:
            verdict = "numbers stored as text"
        elif share_date >= threshold:
            verdict = "dates stored as text"
        else:
            verdict = "text / category"

        # --- 6. Plain-language list of problems -----------------------------------
        problems = []
        if n_nan + n_blank + n_placeholder:
            problems.append("hidden or explicit missing values")
        # A numeric or date column where not every real value converts.
        if verdict != "text / category":
            share = share_num if verdict.startswith("numbers") else share_date
            if share < 1:
                problems.append("some values will not convert")
        if n_padded:
            problems.append("leading/trailing spaces")
        if n_case_variants:
            problems.append("same category in different capitalisation")

        # Collect this column's results as one row of the report.
        rows.append({
            "column": col, "rows": n, "nan": n_nan, "blank_strings": n_blank,
            "placeholders": n_placeholder, "padded_values": n_padded,
            "share_numeric": round(share_num, 3), "share_date": round(share_date, 3),
            "case_variants": n_case_variants, "looks_like": verdict,
            "check": "; ".join(problems) or "ok",          # "ok" if the list is empty
        })

    # Turn the list of rows into a table.
    out = pd.DataFrame(rows)
    if out.empty:                               # no text columns at all
        return out
    # Sort so that columns with problems come first, then alphabetically.
    # The key turns "check" into True/False (True = ok), and False sorts before True.
    return out.sort_values(["check", "column"],
                           key=lambda c: c.eq("ok") if c.name == "check" else c)


# --- Follow-up checks -------------------------------------------------------------

def bad_values(df: pd.DataFrame, col: str, kind: str = "number", top: int = 20) -> pd.DataFrame:
    """Show the values in one column that do NOT convert, and how often each occurs.

    kind: "number" or "date".
    top: how many different bad values to show at most.
    """
    s = df[col]
    # Convert the whole column the same way check_types does.
    conv = _clean_number(s) if kind == "number" else _to_date(s.astype(str))
    # Keep only the rows where conversion failed (the result is missing).
    bad = s[conv.isna()]
    # Count each distinct bad value, most frequent first.
    counts = bad.astype(str).value_counts(dropna=False).head(top)
    # repr() shows the value with quotes, so spaces become visible:
    # a single space is shown as ' ' instead of looking like nothing.
    return pd.DataFrame({"value_as_seen": [repr(v) for v in counts.index],
                         "count": counts.values})


def numeric_sentinels(df: pd.DataFrame, values=(-1, 0, 9, 99, 999, 9999, 99999)) -> pd.DataFrame:
    """Count numbers that are often used as codes for "missing" (e.g. -1 or 999).

    A count here is not proof of an error; it is a reason to look at the column.
    A sentinel that is also the column's minimum or maximum is more suspicious,
    because codes are usually chosen to sit outside the normal range.
    """
    rows = []
    for col in df.select_dtypes("number").columns:      # numeric columns only
        # Skip 0/1 flag columns: there 0 is a real answer ("no"), not a code.
        if df[col].nunique() <= 2:
            continue
        for v in values:
            k = int((df[col] == v).sum())               # how many rows equal this value
            if k:                                       # report only values that occur
                rows.append({"column": col, "value": v, "count": k,
                             "share": round(k / len(df), 3),
                             "is_max_or_min": v in (df[col].max(), df[col].min())})
    return pd.DataFrame(rows)


# --- Automatic report: no column names needed -------------------------------------

def all_bad_values(df: pd.DataFrame, threshold: float = 0.9, top: int = 10) -> pd.DataFrame:
    """Find the problem values in EVERY column that needs it, without naming any column.

    How it works:
      1. check_types() decides which text columns are really numbers or dates.
      2. For each of those, bad_values() lists the values that will not convert.
    Text/category columns are skipped: there every value is valid text.

    Returns one table: column, kind, the bad value (spaces made visible), count.
    An empty table means no numeric or date column has values that fail to convert.
    """
    report = check_types(df, threshold)
    parts = []
    if report.empty:
        return pd.DataFrame(columns=["column", "kind", "value_as_seen", "count"])
    for _, row in report.iterrows():                     # one report row per column
        if row["looks_like"] == "numbers stored as text":
            kind = "number"
        elif row["looks_like"] == "dates stored as text":
            kind = "date"
        else:
            continue                                     # text/category: nothing to convert
        bad = bad_values(df, row["column"], kind=kind, top=top)
        if len(bad):                                     # only columns that have bad values
            bad.insert(0, "kind", kind)                  # add two columns at the front
            bad.insert(0, "column", row["column"])
            parts.append(bad)
    if not parts:
        return pd.DataFrame(columns=["column", "kind", "value_as_seen", "count"])
    return pd.concat(parts, ignore_index=True)           # stack the per-column tables


def full_report(df: pd.DataFrame, threshold: float = 0.9) -> dict:
    """Run every check on a DataFrame in one call and show the results.

    Use it right after loading RAW data, before any cleaning:
        from dq_checks import full_report
        res = full_report(df)

    It shows three tables (in a notebook nicely formatted, elsewhere as text):
      1. column types: one row per text column, problems first
      2. bad values: the values that stop numeric/date columns from converting
      3. possible codes for missing in numeric columns (-1, 999 ...)
    and returns them in a dictionary, so you can keep working with them:
        res["types"], res["bad_values"], res["sentinels"]
    """
    results = {
        "types": check_types(df, threshold),
        "bad_values": all_bad_values(df, threshold),
        "sentinels": numeric_sentinels(df),
    }
    titles = {
        "types": "1. Column types (text columns only; problems first)",
        "bad_values": "2. Values that will not convert (numeric and date columns)",
        "sentinels": "3. Possible codes for missing values in numeric columns",
    }
    # In Jupyter, display() draws tables; outside Jupyter fall back to print().
    try:
        from IPython.display import display
    except ImportError:
        display = print
    for key, table in results.items():
        print("\n" + titles[key])
        if table.empty:
            print("   nothing found")
        else:
            display(table)
    # Short summary: which columns need attention.
    flagged = results["types"].loc[results["types"]["check"] != "ok", "column"].tolist() \
        if not results["types"].empty else []
    print("\nColumns to look at:", ", ".join(flagged) if flagged else "none")
    return results


# --- Self-test ------------------------------------------------------------------
# This part runs only when the file itself is run (python dq_checks.py or
# %run dq_checks.py), not when it is imported. It builds a small table with one
# example of each problem, so you can see that every check works.
if __name__ == "__main__":
    demo = pd.DataFrame({
        "amount": ["12.5", " ", "N/A", "1,234.50", "7"],         # blank, placeholder, thousands comma
        "amount_eu": ["12,5", "3,0", "1.234,56", "8", "-"],      # European decimals, "-" as missing
        "signup": ["2024-01-05", "2024-02-11", "unknown", "2024-03-01", "2024-03-09"],  # dates as text
        "answer": ["Yes", "yes ", "No", "YES", "No"],            # capitalisation and a stray space
    })
    pd.set_option("display.width", 200)
    full_report(demo)
