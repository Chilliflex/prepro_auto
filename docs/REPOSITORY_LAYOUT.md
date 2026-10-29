# Repository layout

| Folder | Contents |
|---|---|
| app/ | Application API, services, preprocessing, training and web UI |
| prepro_auto/ | Public Python API and CLI |
| tests/ | Python and frontend tests |
| scripts/ | Development and documentation utilities |
| sdk/ | Separate API client package |
| docs/ | Guides, architecture, screenshots and assets |
| examples/ | Notebook, standalone example, curated dataset and demo video |
| integrations/agensi/ | Skill source, build helper and integration tests |
| .github/ | CI configuration |

Packaging metadata, dependency lists, license and publishing instructions remain
at the root. Generated dist/, build/, outputs/, virtual environments, databases
and storage directories are excluded from this public source archive.

See [PUBLIC_SOURCE.md](../PUBLIC_SOURCE.md) for setup and packaging notes.
