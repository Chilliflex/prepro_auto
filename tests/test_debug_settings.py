"""Configuration imports must work in notebook hosts with DEBUG=release."""
import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_debug_is_off_without_any_notebook_workaround(monkeypatch):
    monkeypatch.delenv('DEBUG', raising=False)
    monkeypatch.delenv('PREPRO_AUTO_DEBUG', raising=False)
    assert Settings(_env_file=None).DEBUG is False


@pytest.mark.parametrize('value,expected', [
    ('release',False),(' RELEASE ',False),('production',False),('prod',False),
    ('debug',True),('development',True),('dev',True),
    ('false',False),('true',True),('0',False),('1',True),('off',False),('on',True),
    ('no',False),('yes',True),('False',False),('True',True),
])
def test_legacy_debug_labels_and_booleans(monkeypatch, value, expected):
    monkeypatch.delenv('PREPRO_AUTO_DEBUG', raising=False)
    monkeypatch.setenv('DEBUG',value)
    assert Settings(_env_file=None).DEBUG is expected


@pytest.mark.parametrize('value,expected',[('true',True),('false',False)])
def test_prefixed_debug_overrides_inherited_release(monkeypatch,value,expected):
    monkeypatch.setenv('DEBUG','release')
    monkeypatch.setenv('PREPRO_AUTO_DEBUG',value)
    assert Settings(_env_file=None).DEBUG is expected


def test_unknown_value_still_fails_validation(monkeypatch):
    monkeypatch.setenv('PREPRO_AUTO_DEBUG','truue')
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_dotenv_and_constructor_priority(monkeypatch,tmp_path):
    monkeypatch.delenv('PREPRO_AUTO_DEBUG',raising=False)
    monkeypatch.delenv('DEBUG',raising=False)
    dotenv=tmp_path/'settings.env'
    dotenv.write_text('PREPRO_AUTO_DEBUG=true\n',encoding='utf-8')
    assert Settings(_env_file=dotenv).DEBUG is True
    monkeypatch.setenv('DEBUG','release')
    assert Settings(_env_file=dotenv).DEBUG is False  # environment precedes .env
    monkeypatch.setenv('PREPRO_AUTO_DEBUG','false')
    assert Settings(_env_file=dotenv,DEBUG=True).DEBUG is True


def test_public_file_launch_with_release_in_fresh_process(tmp_path):
    """Exercise the user's exact import path without starting a second server."""
    env=dict(os.environ,DEBUG='release',LLM_PROVIDER='',DATABASE_URL='sqlite:///'+(tmp_path/'test.db').as_posix(),
             LOCAL_STORAGE_DIR=str(tmp_path/'storage'),STORAGE_BACKEND='local')
    env.pop('PREPRO_AUTO_DEBUG',None)
    program='''
import tempfile
from pathlib import Path
from unittest.mock import patch
import prepro_auto
from app.core.config import settings
assert settings.DEBUG is False
with tempfile.TemporaryDirectory() as directory:
    path=Path(directory)/'data.csv'
    path.write_text('bath,size\\n3,2\\n4,3\\n',encoding='utf-8')
    with patch('app.notebook.launch',return_value='session') as launch:
        result=prepro_auto.launch_file(path,domain='general',dataset_type='tabular',port=None,open_browser=False)
        assert result == 'session'
        assert launch.call_args.args[0].shape == (2,2)
print('Public launch_file parses the file successfully with DEBUG=release')
'''
    result=subprocess.run([sys.executable,'-c',program],env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
