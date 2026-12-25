# AutoReRep-Skill

Use the skill when you want your existing coding assistant to investigate a model in its own project. The assistant supplies the model, terminal, permissions and execution environment. Python 3.11 or newer is enough to install the skill and query the library. Your experiment still needs its own dependencies.

## Install in a research project

Run one command from this checkout. Replace the final argument with the existing project directory. On Windows use `py -3.12` in place of `python` if needed.

```sh
python AutoReRep-Skill/install.py codex --project "/path/to/project"
python AutoReRep-Skill/install.py claude --project "/path/to/project"
```

| Host | Project path | Explicit invocation |
| --- | --- | --- |
| [Codex](https://developers.openai.com/codex/skills/) | `.agents/skills/autorerep/` | `$autorerep` |
| [Claude Code](https://code.claude.com/docs/en/skills) | `.claude/skills/autorerep/` | `/autorerep` |

For a personal installation, replace `--project "/path/to/project"` with `--user`. The installer refuses to replace an existing skill. The installed copy is self-contained. Review local edits before replacing it for an update. Other [Agent Skills](https://agentskills.io/specification) hosts can use the complete [autorerep directory](../AutoReRep-Skill/autorerep). Keep its lowercase directory name.

Start a session in the research project and give the host a goal, the input locations and permitted resources. Ask for diagnosis only if no change is authorized. For example, ask why the same checkpoint fails on one site, allow CPU analysis of training data, and reserve evaluation labels. Expect a measured observation, competing predictions, a source-linked method choice, a discriminating test and a scoped conclusion. The host should disclose missing evidence and whether review was independent.

## Check the library

From the repository root run

```sh
python -I -S AutoReRep-Skill/autorerep/scripts/kb.py stats
python -I -S AutoReRep-Skill/autorerep/scripts/kb.py search "label shift" --kind unit
python -I -S tests/test_skill_search.py
```

The workbench and skill share the paper collection. Its 252 research units span seven domains and connect to 150 methods in 15 families through 1,044 typed relations. This edition includes authored analysis cards, bibliographic metadata and source locators. It omits article PDFs, checkpoints, private studies and the optional extension. Use the original paper for attribution and verify claims against the cited location.

The portable script ranks local text. The workbench can additionally use project state and prior observations. The same query can return a different order. The script does not contact a model service or modify the catalog. The host may send selected data to its provider. Check its permissions and isolate evaluation data before starting. The skill supplies research procedures. It cannot enforce a sandbox or supply independent review by itself.
