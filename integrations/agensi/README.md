# Agensi skill source

Skill 1.1.1 targets PrePro Auto 4.0.0. The prepro-auto/ directory contains
SKILL.md, configuration examples, references and the two Python helper scripts.
This variant uses file-based execution; platform delivery must provide authorized
access to those files. Marketplace approval is not implied by this source archive.

From the repository root, run:

```text
python integrations/agensi/build_skill.py
```

The builder produces dist/agensi/prepro-auto-skill-1.1.1.zip, a checksum and a
manifest. The ZIP uses a 14-file allowlist with SKILL.md at root.

Read prepro-auto/SKILL.md for runtime requirements and network access. Integration
tests are in tests/test_skill.py. Set PREPRO_SKILL_TEST_PYTHON to an interpreter
with PrePro Auto 4.0.0 installed to run runtime tests, and optionally set
PREPRO_SKILL_TEST_INSTALL=1 to test installation from PyPI. Run:

```text
python -m pytest -c integrations/agensi/pytest.ini integrations/agensi/tests
```

Private submission drafts, review correspondence and local validation reports
are not included in this public source archive.
