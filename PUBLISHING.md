# Publishing PrePro Auto 4.0.0

The PyPI distribution stays **prepro-auto**. Users still run `import prepro_auto`
and the `prepro_auto` command. Hyphens and underscores normalize to the same
distribution name; create a new release of the existing project.

Version 4.0.0 is set in `pyproject.toml` and `app/core/config.py`. The README is
the package description displayed on PyPI. The commands below are for Windows
**Command Prompt (CMD)** and upload only this release's two files.

This is a breaking release: the one-call automatic cleaning API and bulk UI
button are removed. Guided Clean stages remain. See CHANGELOG.md for migration
notes. Building these files does not publish them; uploads below are manual.

## 1. Build and check the distributions

```cmd
cd /d C:\projects\prepro_auto
python -m pip install --upgrade build twine
python -m build --outdir dist\4.0.0
python -m twine check --strict dist\4.0.0\prepro_auto-4.0.0-py3-none-any.whl dist\4.0.0\prepro_auto-4.0.0.tar.gz
```

Do not use `dist/*` for this release: older release artifacts are in that
directory. Keep the validated wheel and source archive together and upload the
same files to both indexes.

Check the packaged UI and recent notebook features:

```cmd
python -c "import zipfile; z=zipfile.ZipFile(r'dist\4.0.0\prepro_auto-4.0.0-py3-none-any.whl'); required=['app/web/workbench.html','app/web/review.html','app/web/vendor/plotly-basic.min.js','app/services/filter_intent.py','app/services/decision_evidence.py']; assert all(p in z.namelist() for p in required); print('\n'.join(required)); assert b'def connect(' in z.read('prepro_auto/__init__.py')"
```

If you change code or documentation after building, rebuild and rerun checks
before uploading. Run the project's Python and JavaScript tests before release;
the Python suite writes datasets and runs, so use disposable database/storage:

```cmd
setlocal
if not exist outputs\release-tests-4.0.0 mkdir outputs\release-tests-4.0.0
set "DATABASE_URL=sqlite:///./outputs/release-tests-4.0.0/test.db"
set "LOCAL_STORAGE_DIR=./outputs/release-tests-4.0.0/storage"
set "STORAGE_BACKEND=local"
python -m pytest -q
endlocal
node --test tests/test_ai_settings.js tests/test_ai_training_ui.js tests/test_card_evidence_ui.js tests/test_chat_expression.js tests/test_train_picker_ui.js tests/test_workbench_sync.js
```

Install `.[dev]` in a development environment if pytest/httpx are missing.
Optional heavy-model tests can skip when their dependencies are unavailable.

## 2. Upload to TestPyPI

```cmd
python -m twine upload --repository testpypi dist\4.0.0\prepro_auto-4.0.0-py3-none-any.whl dist\4.0.0\prepro_auto-4.0.0.tar.gz
```

Use your **TestPyPI** token when prompted. If your Twine version asks for a
username and password, use `__token__` as the username and paste the token as
the password. Newer versions can ask directly for the token. Tokens are not
shared between TestPyPI and real PyPI.

Open [the 4.0.0 TestPyPI page](https://test.pypi.org/project/prepro-auto/4.0.0/)
and inspect the description and files.

## 3. Verify outside the source checkout

Install the exact local wheel in a new environment first. Its core dependencies
come from normal PyPI. Then replace only the project package with the TestPyPI
copy, using `--no-deps` so dependencies are not resolved from the test index.

Choose a new verification directory if this one already contains other work:

```cmd
mkdir C:\projects\verify_prepro_400
cd /d C:\projects\verify_prepro_400
python -m venv testenv
testenv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install C:\projects\prepro_auto\dist\4.0.0\prepro_auto-4.0.0-py3-none-any.whl
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps --force-reinstall prepro-auto==4.0.0
python -m pip check
python -c "from importlib.metadata import version; import prepro_auto; print(version('prepro-auto')); print(prepro_auto.__file__); assert version('prepro-auto') == '4.0.0'; assert callable(prepro_auto.connect)"
prepro_auto
```

Open `http://127.0.0.1:8000/workbench`. Confirm the page loads, upload a small
file, apply a transform and export the current data. Stop the server with
Ctrl+C when finished.

For the notebook check, select this environment's kernel, then use:

```python
import prepro_auto

session = prepro_auto.launch_file(r"C:\path\to\your\data.csv", open_browser=True)
df = session.current()
print(session.job_id, df.shape)
```

Apply a change in that exact UI job, fetch `session.current()` again, edit the
fresh frame, then call `session.update(df)`. Confirm **View data -> Current**
reflects the update. Confirm the removed bulk cleaning button is absent and use the individual
Clean stages. No `DEBUG` environment assignment is needed. Test Excel
with a real workbook; `.xlsx`/`.xlsm` and `.xls` readers are core dependencies.
To resume an edited UI job, use its **Copy notebook connection** button.

## 4. Upload the validated files to real PyPI

Run this only when the checks above pass and you intend to publish 4.0.0:
Leave the verification environment first so the command uses the interpreter
where you installed Twine in step 1.

```cmd
deactivate
cd /d C:\projects\prepro_auto
python -m twine upload dist\4.0.0\prepro_auto-4.0.0-py3-none-any.whl dist\4.0.0\prepro_auto-4.0.0.tar.gz
```

Use your **real PyPI** token. View the release at
[PyPI: prepro-auto 4.0.0](https://pypi.org/project/prepro-auto/4.0.0/).
Published filenames cannot be reused with changed contents; corrections need
another version such as 4.0.1. A yank does not let you replace those files.

## 5. Confirm the published package

From the verification environment, outside the source checkout:

```cmd
cd /d C:\projects\verify_prepro_400
testenv\Scripts\activate
python -m pip install --index-url https://pypi.org/simple/ --no-deps --force-reinstall prepro-auto==4.0.0
python -m pip check
python -c "from importlib.metadata import version; import prepro_auto; print(version('prepro-auto'), prepro_auto.__file__); assert version('prepro-auto') == '4.0.0'; assert callable(prepro_auto.connect)"
prepro_auto
```

Existing users upgrade with `python -m pip install --upgrade prepro-auto` and
restart their notebook kernels and app servers once.

## 6. Tag the corresponding Git commit

This source directory may be an extracted archive. Run these commands in your
actual Git clone after committing the exact release source and documentation:

```cmd
git tag v4.0.0
git push origin v4.0.0
```

Create a GitHub release from that tag and describe the breaking removal of
the one-call automatic cleaning API and bulk UI button, the guided replacement,
and the imputation and exported-version fixes in CHANGELOG.md. Upload the same distribution files if you
also attach artifacts there.

Official references: [Packaging Python Projects](https://packaging.python.org/en/latest/tutorials/packaging-projects/),
[Using TestPyPI](https://packaging.python.org/en/latest/guides/using-testpypi/),
and [Twine](https://twine.readthedocs.io/en/stable/).
