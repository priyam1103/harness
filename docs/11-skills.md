# 11 — Skills

**Code:** [`src/harness/skills.py`](../src/harness/skills.py), [`skills/`](../skills)

## Context

Agents should be able to use a library of instructions ("how to write a report", "how to take meeting notes") without paying for all of them in every request's context.

## Decisions

### Progressive disclosure, the Anthropic skills format
- A skill is `skills/<name>/SKILL.md` with YAML frontmatter (`name`, `description`) and a body of instructions.
- **At startup only the names and descriptions are read.** They become the description of a single `load_skill(name)` tool — the model always sees tool descriptions, so it knows what skills exist without their text using context.
- **The full body is sent only when the model calls `load_skill`**, as the tool result, plus the skill's folder path so it can `read_file` extra resources (templates, examples) only if needed.
- **Rejected — listing skills in the system prompt:** works too, but the tool description puts the list exactly where the model looks when choosing actions, and needs no prompt plumbing.

### Details
- `read_skill` splits frontmatter and body (`split("---", 2)`, so a `---` inside the body is safe).
- The body is read fresh on every load, so edits apply without restart; new skills or changed descriptions need a restart (the list is built at startup).
- `load_skill` is registered as read-only, no approval, 10s timeout, available to every role.
- No `skills/` folder → no tool at all.

### Example skills
| Skill | Exercises |
|---|---|
| `report-writing` | a formatting skill |
| `meeting-notes` | a skill with an extra file (`template.md`) read on demand |
| `python-script` | code conventions |
| `trip-planning` | combining a skill with `ask_user` and `web_search` |

Verified: asked for a report file, the model loaded `report-writing` first and followed its format.

## Optimisations done

- Skill text costs tokens only when used.
- Resources load in three levels: list → body → extra files.

## Known limitations

- Loose prompts don't trigger skills (the model must match the description).
- Read from the folder you run `harness` from.
- No per-skill tool restrictions or dependencies.

## Future work

- Sharper descriptions / examples to improve matching; measure trigger rates per model.
- Skills from multiple folders (user-level and project-level).
- Skill-declared tool requirements.
