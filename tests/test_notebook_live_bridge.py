"""Public notebook APIs and a real HTTP workbench need no DEBUG workaround."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("debug", [None, "release", "false", "true"])
def test_live_notebook_ui_roundtrip_without_environment_setup_in_notebook(tmp_path, debug):
    env = dict(os.environ)
    env.pop("PREPRO_AUTO_DEBUG", None)
    env.pop("DEBUG", None)
    if debug is not None:
        env["DEBUG"] = debug
    env.update(DATABASE_URL="sqlite:///" + (tmp_path / "test.db").as_posix(),
               LOCAL_STORAGE_DIR=str(tmp_path / "storage"), STORAGE_BACKEND="local", LLM_PROVIDER="")
    program = r'''
import json
from pathlib import Path
from urllib.request import Request, urlopen
import pandas as pd
import prepro_auto

path = Path(__import__('sys').argv[1]) / 'houses.csv'
pd.DataFrame({
    'location': ['city'] * 13320, 'size': [2] * 13320,
    'total_sqft': [1056] * 13320, 'bath': [2] * 13146 + [4] * 174,
    'price': [39.07] * 13320,
    'extra1': 1, 'extra2': 2, 'extra3': 3, 'extra4': 4,
}).to_csv(path, index=False)
session = prepro_auto.launch_file(path, open_browser=False)
assert session.current().shape == (13320, 9)
def request(suffix, body=None):
    url = session.base + '/api/v1/datasets/' + session.job_id + suffix
    req = Request(url, data=json.dumps(body).encode() if body is not None else None,
                  headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=20) as response:
        return json.load(response)
request('/transform/preset', {'operation': 'drop_columns',
                            'params': {'columns': ['extra1', 'extra2', 'extra3', 'extra4']}})
request('/transform/expression', {'expression': "df[df['bath'] <= df['size'] + 1]"})
df = session.current()
assert df.shape == (13146, 5), df.shape
assert (df['bath'] <= df['size'] + 1).all()
session.update(df.drop(columns='bath'))
view = request('/view')
assert (view['row_count'], view['column_count']) == (13146, 4), view
resumed = prepro_auto.connect(session.url)
assert resumed.job_id == session.job_id and resumed.current().shape == (13146, 4)
assert resumed.version == 3
request('/transform/preset', {'operation': 'create_column', 'params': {'new_name': 'from_ui', 'value': 7}})
assert resumed.current()['from_ui'].eq(7).all()
print('LIVE_ROUNDTRIP_OK 13320x9 -> UI 13146x5 -> notebook 13146x4 -> UI edit pulled')
'''
    result = subprocess.run([sys.executable, "-c", program, str(tmp_path)],
                            cwd=Path(__file__).resolve().parents[1], env=env,
                            capture_output=True, text=True, timeout=75)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "LIVE_ROUNDTRIP_OK" in result.stdout
