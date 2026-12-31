"""Documentation consistency and privacy guards for ufactory_genesis_examples.

Pure file parsing: runs in CI without Genesis, Torch or a controller.
"""

from __future__ import annotations

import ast
import re
import shlex
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[2]
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_ANCHOR = re.compile(r"<a\s+(?:id|name)=\"([^\"]+)\"")
LINE_ANCHOR = re.compile(r"^L(\d+)(?:-L(\d+))?$")
FENCE = re.compile(r"^\s*(```|~~~)")

_SENSITIVE_ID = re.compile(
    r"\b(?:AI1500[0-9A-Z]{8,}|(?:XF|XI|XS)1305[0-9A-Z]{6,}|LI1006[0-9A-Z]{6,}|UF[0-9]{4}[0-9A-Z]{6,}"
    r"|147122076712|L56A13|192\.168\.\d+\.\d+)\b|/home/uf\b"
)


def _tracked(pattern: str = "*") -> list[Path]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout to list tracked files")
    names = subprocess.run(
        ["git", "ls-files", pattern], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [ROOT / name for name in names]


def _prose_lines(text: str) -> list[str]:
    lines, fenced = [], False
    for line in text.splitlines():
        if FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(line)
    return lines


def _slug(heading: str) -> str:
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    anchors: set[str] = set()
    seen: Counter[str] = Counter()
    for line in _prose_lines(path.read_text(encoding="utf-8")):
        heading = re.match(r"^#{1,6}\s+(.*?)\s*#*\s*$", line)
        if heading:
            slug = _slug(heading.group(1))
            anchors.add(slug if seen[slug] == 0 else f"{slug}-{seen[slug]}")
            seen[slug] += 1
        anchors.update(HTML_ANCHOR.findall(line))
    return anchors


def _link_problems(doc: Path) -> list[str]:
    problems = []
    for line in _prose_lines(doc.read_text(encoding="utf-8")):
        for target in LINK.findall(line):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target):
                continue
            path_part, _, anchor = unquote(target).partition("#")
            dest = (doc.parent / path_part).resolve() if path_part else doc
            where = f"{doc.relative_to(ROOT)} -> {target}"
            if not dest.exists():
                problems.append(f"{where}: missing file")
                continue
            if not anchor or dest.is_dir():
                continue
            lines = LINE_ANCHOR.match(anchor)
            if lines:
                last = int(lines.group(2) or lines.group(1))
                count = len(dest.read_text(encoding="utf-8", errors="replace").splitlines())
                if last > count:
                    problems.append(f"{where}: line {last} > {count}")
            elif dest.suffix == ".md" and anchor not in _anchors(dest):
                problems.append(f"{where}: no heading anchor")
    return problems


def test_relative_links_and_anchors_resolve() -> None:
    problems = [problem for doc in _tracked("*.md") for problem in _link_problems(doc)]
    assert not problems, "\n".join(problems)


def _commands(path: Path) -> list[str]:
    commands, fenced = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if FENCE.match(line):
            fenced = not fenced
            continue
        stripped = line.strip()
        if fenced and stripped and not stripped.startswith("#"):
            commands.append(stripped)
    return commands


def _translation_pairs() -> list[tuple[Path, Path]]:
    docs = set(_tracked("*.md"))
    return [
        (doc, doc.with_name(doc.stem + "_zh.md")) for doc in sorted(docs) if doc.with_name(doc.stem + "_zh.md") in docs
    ]


def test_english_and_chinese_guides_show_the_same_commands() -> None:
    pairs = _translation_pairs()
    assert len(pairs) >= 5
    mismatched = [str(en.relative_to(ROOT)) for en, zh in pairs if _commands(en) != _commands(zh)]
    assert not mismatched, mismatched


def _extract_rl_script_flags(script_path: Path) -> dict[str, bool]:
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    flags: dict[str, bool] = {}
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
        ):
            continue
        option_strings = [
            arg.value
            for arg in node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-")
        ]
        if not option_strings:
            continue
        action = next(
            (
                kw.value.value
                for kw in node.keywords
                if kw.arg == "action" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
            ),
            None,
        )
        takes_value = action not in {"store_true", "store_false", "count", "version", "help"}
        for flag in option_strings:
            flags[flag] = takes_value
    return flags


def _fenced_shell_commands(doc: Path) -> list[str]:
    commands: list[str] = []
    buf: list[str] = []
    fenced = False
    for line in doc.read_text(encoding="utf-8").splitlines():
        if FENCE.match(line):
            if fenced and buf:
                commands.append(" ".join(buf))
                buf = []
            fenced = not fenced
            continue
        if not fenced:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if buf:
                commands.append(" ".join(buf))
                buf = []
            continue
        if stripped.endswith("\\"):
            buf.append(stripped[:-1].strip())
        else:
            buf.append(stripped)
            commands.append(" ".join(buf))
            buf = []
    return commands


def test_notice_asset_paths_exist() -> None:
    text = (ROOT / "NOTICE").read_text(encoding="utf-8")
    paths = [token for token in re.findall(r"`(examples/[^`]+)`", text)]
    assert paths
    missing = [path for path in paths if not (ROOT / path).exists()]
    assert not missing, missing


def test_rl_and_simulation_readme_commands_match_entry_flags() -> None:
    docs = sorted(
        doc
        for doc in _tracked("*.md")
        if doc.is_relative_to(ROOT / "examples" / "rl") or doc.is_relative_to(ROOT / "examples" / "simulation")
    )
    checked = 0
    for doc in docs:
        rel = doc.relative_to(ROOT)
        for cmd in _fenced_shell_commands(doc):
            tokens = shlex.split(cmd, comments=True)
            if len(tokens) < 3 or tokens[0] not in {"python", "python3"} or tokens[1] != "-m":
                continue
            module = tokens[2]
            if not module.startswith(("examples.rl.", "examples.simulation.")):
                continue
            script = ROOT / Path(*module.split(".")).with_suffix(".py")
            if not script.is_file():
                pkg_run = ROOT / Path(*module.split(".")) / "run.py"
                if pkg_run.is_file():
                    script = pkg_run
            assert script.is_file(), f"{rel}: unknown example module {module}"
            flag_specs = _extract_rl_script_flags(script)
            checked += 1
            argv = tokens[3:]
            for idx, tok in enumerate(argv):
                if not tok.startswith("-") or re.fullmatch(r"-\d+(?:\.\d+)?", tok):
                    continue
                flag = tok.split("=", 1)[0]
                assert flag in flag_specs, f"{rel}: {module} has no option {flag!r} in `{cmd}`"
                if "=" not in tok and not flag_specs[flag] and idx + 1 < len(argv):
                    assert argv[idx + 1].startswith("-"), (
                        f"{rel}: boolean flag {flag!r} on {module} takes no value (got {argv[idx + 1]!r})"
                    )
    assert checked >= 25


def test_rl_docs_inline_flags_and_checkpoint_versions() -> None:
    for doc_rel, forbidden_eval_hint in (
        ("examples/rl/pick_place/README.md", "or pass `-e"),
        ("examples/rl/pick_place/README_zh.md", "或传入 `-e"),
    ):
        text = (ROOT / doc_rel).read_text(encoding="utf-8")
        assert forbidden_eval_hint not in text, doc_rel
        assert "`evaluate.py`" in text and "`--checkpoint`" in text, doc_rel
        assert "config.yaml" in text and "*.vec_normalize.json" in text, doc_rel

    for doc_rel in ("examples/rl/reach/README.md", "examples/rl/reach/README_zh.md"):
        text = (ROOT / doc_rel).read_text(encoding="utf-8")
        assert "config.yaml" in text and "*.vec_normalize.json" in text, doc_rel

    for doc_rel, bad_phrase, dict_word in (
        ("examples/rl/README.md", "pure `torch.Tensor` 5-tuple", "dict"),
        ("examples/rl/README_zh.md", "纯 `torch.Tensor` 5 元组", "字典"),
    ):
        line = next(
            line for line in (ROOT / doc_rel).read_text(encoding="utf-8").splitlines() if "BatchedEnvProtocol" in line
        )
        assert bad_phrase not in line, doc_rel
        assert "extras" in line and dict_word in line, doc_rel


def test_tracked_files_contain_no_real_serials_or_lab_ips() -> None:
    hits: list[str] = []
    this_file = Path(__file__).resolve()
    for path in _tracked("*.md") + _tracked("*.py"):
        if path.resolve() == this_file:
            continue
        rel = path.relative_to(ROOT)
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = _SENSITIVE_ID.search(line)
            if match:
                hits.append(f"{rel}:{lineno}: {match.group(0)}")
    assert not hits, "\n".join(hits)


def test_pyproject_declares_train_config_package_data_and_no_unused_deps() -> None:
    import tomllib

    from packaging.requirements import Requirement

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = {Requirement(spec).name.lower() for spec in pyproject["project"]["dependencies"]}
    assert {"scipy", "trimesh", "pin", "pinocchio", "coal", "hpp-fcl", "ikpy"}.isdisjoint(deps)
    pkg_data = pyproject["tool"]["setuptools"]["package-data"]
    assert pkg_data["examples.rl.reach"] == ["train_config.yaml"]
    assert pkg_data["examples.rl.pick_place"] == ["train_config.yaml"]
    assert pkg_data["examples.rl.sim2real_pick_place.rl"] == ["train_config.yaml"]
    assert pkg_data["examples.simulation.bio_g2_microplate"] == ["assets/microplate/*"]
