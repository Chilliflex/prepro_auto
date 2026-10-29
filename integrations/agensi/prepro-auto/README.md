# PrePro Auto agent integration

Skill version **1.1.1**, targeting **prepro-auto 4.0.0**.

This package lets a shell-capable agent work with a persistent local dataset: inspect real rows, review cleaning evidence, preview transformations, commit approved changes, export data, and compare supervised models before evaluating one champion. It includes its own helpers and instructions; no GitHub checkout is required. Setup downloads the free MIT-licensed Python package and its dependencies from PyPI.

Start with [setup instructions](references/setup.md). Agent instructions are in [SKILL.md](SKILL.md). [examples/sample.csv](examples/sample.csv) is synthetic demonstration data, not a user dataset or an accuracy benchmark.

The integration needs Python 3.10+, local command execution, writable storage, loopback HTTP and network access for the initial install. The workbench is local and single user. Python dependencies and runtime state are deliberately excluded from the ZIP. Optional AI SDKs, boosting libraries, ONNX tools and a notebook interface are not installed by this skill. No API key or Agensi account is required for its local Python workflows; Agensi separately controls marketplace access.

For a locally supplied ZIP you are authorized to install, extract its contents into a folder named `prepro-auto` in your agent's supported skills directory, or give the agent its absolute `SKILL.md` path. Agent-specific discovery varies. Marketplace buyers must use Agensi's supported delivery; this package does not bypass its connection or licence restrictions. Local-file access for a paid Agensi delivery still needs platform confirmation.

PrePro Auto: [PyPI](https://pypi.org/project/prepro-auto/4.0.0/) | [documentation and source](https://github.com/Chilliflex/prepro_auto). See [LICENSE](LICENSE) for the included MIT notice. No hosted service, model accuracy guarantee or universal agent compatibility is included.

Author: Shivanshu Pandey <pandeyshivanshu358@gmail.com>.

This revision restores the two-script layout of skill 1.0.0 while targeting PrePro Auto 4.0.0. Read SKILL.md for required execution, local configuration and network endpoints. File-based execution requires the platform to make the helper files available through a supported delivery method.
