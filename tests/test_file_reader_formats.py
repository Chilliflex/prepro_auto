"""Read real workbook bytes and every documented extension through public APIs."""

import io
from pathlib import Path
import zipfile

import pandas as pd
import pytest

import app.notebook as notebook
from app.services.file_reader import FileReadError, SUPPORTED_EXTENSIONS, read_dataframe


def _payload(ext):
    frame = pd.DataFrame({"amount": [10, 20], "city": ["Delhi", "Bengaluru"]})
    buf = io.BytesIO()
    if ext in ("csv", "txt", "tsv"):
        frame.to_csv(buf, index=False, sep="\t" if ext == "tsv" else ",")
    elif ext in ("xlsx", "xlsm"):
        frame.to_excel(buf, index=False, engine="openpyxl")
    elif ext == "xls":
        return (Path(__file__).parent / "fixtures" / "sample.xls").read_bytes()
    elif ext in ("parquet", "pq"):
        frame.to_parquet(buf, index=False)
    elif ext == "feather":
        frame.to_feather(buf)
    else:
        return frame.to_json(orient="records", lines=ext != "json").encode()
    return buf.getvalue()


@pytest.mark.parametrize("ext", sorted(SUPPORTED_EXTENSIONS))
def test_launch_file_documented_formats(ext, tmp_path, monkeypatch):
    path = tmp_path / f"data.{ext}"
    path.write_bytes(_payload(ext))
    # Use the public file-loading path without starting a browser/server.
    monkeypatch.setattr(notebook, "launch", lambda df, **kwargs: df)
    frame = notebook.launch_file(path)
    assert frame.to_dict(orient="list") == {
        "amount": [10, 20], "city": ["Delhi", "Bengaluru"],
    }


@pytest.mark.parametrize("ext", sorted(SUPPORTED_EXTENSIONS))
def test_empty_file_explains_actual_problem(ext):
    with pytest.raises(FileReadError, match=r"empty \(0 bytes\)"):
        read_dataframe(b"", ext)


def test_empty_excel_error_in_public_api(tmp_path):
    path = tmp_path / "data.xlsx"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match=r"data.xlsx.*empty \(0 bytes\)"):
        notebook.launch_file(path)


def test_csv_renamed_to_excel_is_not_silently_loaded():
    with pytest.raises(FileReadError, match="Renaming a CSV"):
        read_dataframe(b"a,b\n1,2\n", "xlsx")


def test_unrelated_zip_is_not_an_excel_workbook():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("notes.txt", "hello")
    with pytest.raises(FileReadError, match="not an Excel"):
        read_dataframe(buf.getvalue(), "xlsx")


def test_excel_reader_dependency_error_names_notebook_fix(monkeypatch):
    def missing_reader(*args, **kwargs):
        raise ImportError("missing openpyxl")
    monkeypatch.setattr(pd, "read_excel", missing_reader)
    with pytest.raises(FileReadError, match="%pip install --upgrade openpyxl"):
        read_dataframe(_payload("xlsx"), "xlsx")


def test_json_columns_are_rows_not_nested_lists():
    frame = read_dataframe(b'{"amount": [10, 20], "city": ["Delhi", "Bengaluru"]}', "json")
    assert frame.shape == (2, 2)
    assert frame["amount"].tolist() == [10, 20]


def test_unequal_json_columns_raise_file_read_error():
    with pytest.raises(FileReadError, match="Could not parse"):
        read_dataframe(b'{"a": [1, 2], "b": [3]}', "json")
