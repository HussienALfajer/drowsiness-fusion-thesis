"""The hand-over tables must cover the Settings tree in both languages."""
import ast
import re

import pytest

from blinkdetect.config import REPO_ROOT


def settings_fields() -> set[str]:
    tree = ast.parse((REPO_ROOT / "src/blinkdetect/config.py").read_text(encoding="utf-8"))
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    result = set()
    for group in classes["Settings"].body:
        if not isinstance(group, ast.AnnAssign) or not isinstance(group.target, ast.Name):
            continue
        assert isinstance(group.annotation, ast.Name)
        for member in classes[group.annotation.id].body:
            if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
                result.add(group.target.id + "." + member.target.id)
    return result


@pytest.mark.parametrize("language", ["de", "en"])
def test_parameter_table_covers_every_settings_field(language: str) -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    german, english = readme.split("# Camera-based blink detection prototype", 1)
    section = german if language == "de" else english
    title = "### Parameter und Grenzwerte" if language == "de" else "### Parameters and Limits"
    table = section.split(title, 1)[1].split("### ", 1)[0]
    found = set(re.findall(r"^\| `([a-z_]+\.[a-z_]+)` \|", table, re.MULTILINE))
    assert found == settings_fields(), f"missing={settings_fields() - found}; stale={found - settings_fields()}"
    for line in table.splitlines():
        if line.startswith("| `"):
            cells = line.strip("|").split("|")
            assert len(cells) == 5 and all(cell.strip() for cell in cells)
