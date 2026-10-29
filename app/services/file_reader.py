"""
File reader: turns stored raw bytes into a pandas DataFrame.

Supports CSV/TSV/TXT, Parquet, Excel, JSON/JSON Lines, and Feather.

Design goals:
  - One entry point: read_dataframe(raw_bytes, extension) -> DataFrame
  - CSV is the messy case (unknown delimiter, encoding, bad rows), so it gets
    the most defensive handling.
  - Every failure raises FileReadError with a human-readable message that the
    API can surface to the developer.
"""

from __future__ import annotations

import io
import json
import zipfile

import pandas as pd

from app.core.logging import get_logger

log = get_logger(__name__)


class FileReadError(Exception):
    """Raised when a file cannot be parsed into a DataFrame."""
    pass


# ── CSV: the defensive path ────────────────────────────────
def _read_csv(data: bytes) -> pd.DataFrame:
    """
    Read CSV with fallbacks for the two things that break real-world CSVs:
    encoding and delimiter.
    """
    # Try common encodings in order. utf-8-sig handles the BOM that Excel adds.
    encodings = ["utf-8-sig", "utf-8", "latin-1", "cp1252"]
    last_err: Exception | None = None

    for enc in encodings:
        try:
            text = data.decode(enc)
        except (UnicodeDecodeError, LookupError) as e:
            last_err = e
            continue

        # Let pandas sniff the delimiter (sep=None + python engine).
        # This handles comma, semicolon, tab, and pipe separated files.
        try:
            df = pd.read_csv(
                io.StringIO(text),
                sep=None,
                engine="python",
                on_bad_lines="warn",   # skip malformed rows instead of crashing
            )
            # Guard: the python-engine sniffer can mis-detect a LETTER as the
            # delimiter on a single-column file (e.g. "value\n1\n2" -> it splits
            # on 'v'). Symptoms: an "Unnamed: 0" column and/or a header whose
            # name looks truncated. When there's no real delimiter on the first
            # line, re-read as a single column.
            first_line = text.splitlines()[0] if text.strip() else ""
            has_real_delim = any(d in first_line for d in [",", ";", "\t", "|"])
            if not has_real_delim and df.shape[1] > 1:
                df = pd.read_csv(
                    io.StringIO(text),
                    sep=",",            # no real delimiter -> parse as one column
                    engine="python",
                    on_bad_lines="warn",
                    skip_blank_lines=False,  # a blank line is a MISSING value, not a row to drop
                )
            if df.shape[1] == 0:
                raise FileReadError("CSV parsed to zero columns.")
            log.info(f"CSV read with encoding={enc}, shape={df.shape}")
            return df
        except FileReadError:
            raise
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue

    raise FileReadError(
        f"Could not parse CSV. Last error: {last_err}"
    )


# ── Parquet ────────────────────────────────────────────────
def _read_parquet(data: bytes) -> pd.DataFrame:
    try:
        return pd.read_parquet(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001
        raise FileReadError(f"Could not parse Parquet: {e}") from e


# ── Excel ──────────────────────────────────────────────────
def _read_excel(data: bytes) -> pd.DataFrame:
    # Select by the actual workbook bytes, not a possibly misleading filename.
    if data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1") or data.startswith(b"\x09\x00\x04\x00"):
        engine = "xlrd"
    elif zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if "xl/workbook.xml" not in archive.namelist():
                raise FileReadError("This ZIP file is not an Excel .xlsx/.xlsm workbook.")
        engine = "openpyxl"
    else:
        raise FileReadError(
            "The contents are not a valid Excel workbook. Renaming a CSV or text "
            "file to .xlsx/.xls does not convert it. Open the source in Excel and "
            "save as an Excel workbook, or use its original file extension."
        )
    try:
        return pd.read_excel(io.BytesIO(data), sheet_name=0, engine=engine)
    except ImportError as e:
        raise FileReadError(
            f"Excel reader '{engine}' is missing or outdated. In your notebook run "
            f"%pip install --upgrade {engine}, then restart the kernel."
        ) from e
    except Exception as e:  # noqa: BLE001
        raise FileReadError(f"Could not parse Excel: {e}") from e


# ── JSON ───────────────────────────────────────────────────
def _read_json(data: bytes) -> pd.DataFrame:
    """
    Accepts two shapes:
      1. A JSON array of objects:  [{"a":1}, {"a":2}]
      2. JSON Lines (one object per line):  {"a":1}\n{"a":2}
    """
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        raise FileReadError("JSON file is empty.")

    # Try a standard JSON array first.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return pd.json_normalize(parsed)
        if isinstance(parsed, dict):
            if parsed and all(isinstance(v, list) for v in parsed.values()):
                return pd.DataFrame(parsed)
            # A single record, including nested fields.
            return pd.json_normalize([parsed])
    except json.JSONDecodeError:
        pass

    # Fall back to JSON Lines.
    try:
        return pd.read_json(io.StringIO(text), lines=True)
    except Exception as e:  # noqa: BLE001
        raise FileReadError(f"Could not parse JSON: {e}") from e


def _read_feather(data: bytes) -> pd.DataFrame:
    try:
        return pd.read_feather(io.BytesIO(data))
    except Exception as e:
        raise FileReadError(f"Could not parse Feather: {e}") from e


# ── Public entry point ─────────────────────────────────────
_READERS = {
    "csv": _read_csv,
    "tsv": _read_csv,
    "txt": _read_csv,
    "parquet": _read_parquet,
    "pq": _read_parquet,
    "xlsx": _read_excel,
    "xls": _read_excel,
    "xlsm": _read_excel,
    "json": _read_json,
    "jsonl": _read_json,
    "ndjson": _read_json,
    "feather": _read_feather,
}
SUPPORTED_EXTENSIONS = frozenset(_READERS)


def read_dataframe(data: bytes, extension: str) -> pd.DataFrame:
    """
    Convert raw file bytes into a pandas DataFrame.

    Raises FileReadError if the format is unsupported or the bytes are invalid.
    """
    ext = extension.lower().lstrip(".")
    reader = _READERS.get(ext)
    if reader is None:
        raise FileReadError(f"No reader for extension '.{ext}'.")
    if not data:
        raise FileReadError(
            "File is empty (0 bytes). Save or download a file containing data and try again."
        )

    try:
        df = reader(data)
    except FileReadError:
        raise
    except Exception as e:
        raise FileReadError(f"Could not parse '.{ext}' file: {e}") from e

    # Normalise: strip whitespace from column names (a constant real-world pain).
    df.columns = [str(c).strip() for c in df.columns]

    if df.shape[0] == 0:
        raise FileReadError("File parsed successfully but contains zero rows.")

    return df
