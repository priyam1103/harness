from pathlib import Path

import yaml
from langchain.tools import tool

from harness.registry import REGISTRY


def read_skill(path: Path) -> tuple[dict, str]:
    """Split a SKILL.md into its YAML frontmatter and its body."""
    text = path.read_text()
    if text.startswith("---"):
        _, front, body = text.split("---", 2)
        return yaml.safe_load(front) or {}, body.strip()
    return {}, text.strip()


def make_skill_tool(skills_dir: str = "skills"):
    """A load_skill tool whose description lists every skill's name and description.
    The full instructions are only sent to the model when it loads a skill."""
    skills = {}
    for path in sorted(Path(skills_dir).glob("*/SKILL.md")):
        meta, _ = read_skill(path)
        skills[meta.get("name", path.parent.name)] = (meta.get("description", ""), path)
    if not skills:
        return None

    index = "\n".join(f"- {name}: {desc}" for name, (desc, _) in skills.items())

    @tool(description=f"Load a skill's full instructions before doing a task it covers.\nAvailable skills:\n{index}")
    def load_skill(name: str) -> str:
        if name not in skills:
            return f"No skill named {name!r}. Available: {', '.join(skills)}"
        path = skills[name][1]
        return f"{read_skill(path)[1]}\n\n(Skill folder: {path.parent})"

    REGISTRY.register(load_skill, replace_existing=True, source="skill", read_only=True, needs_approval=False, timeout=10)
    return load_skill
