"""The checks that belong to no single module — PLAN-09, Part 2.

Every other test file asks whether one module is correct. This one asks whether
the *project* still holds together: the architecture rule that keeps the core
free of Tkinter, the language rule that keeps every sentence in one catalogue,
the configuration rule that keeps every threshold in `config.py`, and the
shutdown rule that keeps a closed window from leaving a camera behind.

They are written as tests rather than as a checklist in a document for the
obvious reason: a checklist is walked once, on the day it is written.

Two of them read the source tree with `ast` instead of `grep`. That is not
pedantry — the word *failed* appears in a dozen docstrings and in the message
key `csv.export_failed`, and a grep-based version of "no English sentence
outside `i18n.py`" would either drown in those or be weakened until it caught
nothing. Parsing lets the rule be stated exactly: *string literals that are not
docstrings and not message keys*.
"""
from __future__ import annotations

import ast
import re
import threading
import time
from pathlib import Path
from string import Formatter
from typing import Final, Iterator

import pytest

from blinkdetect.blink import EyeState
from blinkdetect.config import REPO_ROOT, BlinkSettings, PerclosSettings, Settings
from blinkdetect.i18n import LANGUAGES, MESSAGES

CORE: Final[Path] = REPO_ROOT / "src" / "blinkdetect"
SCRIPTS: Final[Path] = REPO_ROOT / "scripts"
CLIP: Final[Path] = REPO_ROOT / "recordings" / "reference_normal.mp4"

OPEN_TIMEOUT_S: Final[float] = 30.0
"""Ceiling for the first measured frame of the clip. Generous: the model graph
is built inside the capture thread."""


def _modules(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


CORE_MODULES: Final[list[Path]] = _modules(CORE)
SCRIPT_MODULES: Final[list[Path]] = _modules(SCRIPTS)
ALL_MODULES: Final[list[Path]] = CORE_MODULES + SCRIPT_MODULES


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _imported_names(tree: ast.Module) -> set[str]:
    """Every module named by an `import` or a `from … import`, dotted."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


# ---------------------------------------------------------------------------
# 1. architecture
# ---------------------------------------------------------------------------

UI_PACKAGE: Final[str] = "blinkdetect.ui"

ENTRY_POINTS: Final[frozenset[str]] = frozenset({
    # `python -m blinkdetect` has to reach the window somehow. It is an entry
    # point and not core logic: no module under `src/blinkdetect/` imports it,
    # which the test below states rather than leaves to be inferred.
    "src/blinkdetect/__main__.py",
})


@pytest.mark.parametrize("path", CORE_MODULES, ids=_relative)
def test_no_core_module_imports_the_toolkit(path: Path) -> None:
    """Tkinter lives under `ui/` and nowhere else.

    The rule that makes every other stage testable without a display, and the
    reason `pipeline.py` can be driven from a recorded file at all.
    """
    if path.parent.name == "ui":
        return
    offenders = {name for name in _imported_names(_tree(path))
                 if name == "tkinter" or name.startswith("tkinter.")}
    assert not offenders, f"{_relative(path)} imports {sorted(offenders)}"


@pytest.mark.parametrize("path", CORE_MODULES, ids=_relative)
def test_only_an_entry_point_reaches_into_the_interface(path: Path) -> None:
    """The core may not import the window either — not even indirectly.

    Forbidding `import tkinter` alone would be satisfied by a core module that
    imports `blinkdetect.ui.app` and gets the toolkit that way.
    """
    if path.parent.name == "ui" or _relative(path) in ENTRY_POINTS:
        return
    offenders = {name for name in _imported_names(_tree(path))
                 if name == UI_PACKAGE or name.startswith(f"{UI_PACKAGE}.")}
    assert not offenders, f"{_relative(path)} imports {sorted(offenders)}"


def test_nothing_in_the_core_imports_the_entry_point() -> None:
    """Which is what makes the exemption above harmless."""
    for path in CORE_MODULES:
        if _relative(path) in ENTRY_POINTS:
            continue
        assert "blinkdetect.__main__" not in _imported_names(_tree(path)), (
            f"{_relative(path)} imports the entry point")


@pytest.mark.parametrize("path", CORE_MODULES, ids=_relative)
def test_no_core_module_imports_a_script_or_a_tool(path: Path) -> None:
    """`scripts/` and `tools/` consume the core; never the other way round.

    A core module reaching back into `scripts/` would also make the package
    unimportable from anywhere but the repository root.
    """
    offenders = {name for name in _imported_names(_tree(path))
                 if name.split(".")[0] in {"scripts", "tools"}}
    assert not offenders, f"{_relative(path)} imports {sorted(offenders)}"


def _sweep_tree() -> ast.Module:
    return _tree(SCRIPTS / "run_all_steps.py")


def _step_calls(tree: ast.Module) -> list[ast.Call]:
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "Step"]


def _string_tuple(node: ast.expr | None) -> tuple[str, ...]:
    if not isinstance(node, ast.Tuple):
        return ()
    return tuple(item.value for item in node.elts
                 if isinstance(item, ast.Constant) and isinstance(item.value, str))


def _sweep_expectations() -> list[tuple[str, str]]:
    """`(step name, catalogue key)` for every `expect` and `forbid` entry."""
    pairs: list[tuple[str, str]] = []
    for call in _step_calls(_sweep_tree()):
        positional = list(call.args)
        name = positional[0].value if positional else "?"
        keys = _string_tuple(positional[1] if len(positional) > 1 else None)
        for keyword in call.keywords:
            if keyword.arg in {"expect", "forbid"}:
                keys += _string_tuple(keyword.value)
        pairs += [(name, key) for key in keys]
    return pairs


def _min_fragment() -> int:
    """`_MIN_FRAGMENT` read out of the sweep, so the two cannot drift apart."""
    for node in ast.walk(_sweep_tree()):
        if (isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "_MIN_FRAGMENT"
                and isinstance(node.value, ast.Constant)):
            return int(node.value.value)
    raise AssertionError("run_all_steps.py no longer defines _MIN_FRAGMENT")


@pytest.mark.parametrize(
    ("step", "key"), _sweep_expectations(), ids=lambda value: str(value))
@pytest.mark.parametrize("lang", LANGUAGES)
def test_every_sweep_expectation_can_actually_be_matched(
    step: str, key: str, lang: str
) -> None:
    """A sweep expectation that matches nothing is worse than none at all.

    `run_all_steps.py` compares output against the *literal* pieces of a
    message, so a key whose pieces are all shorter than `_MIN_FRAGMENT` would
    check nothing — and the step would pass on its exit code alone while the
    table claims otherwise. The pieces are taken with `string.Formatter`, the
    same decomposition into literal text and `{placeholders}` the sweep's
    regular expression performs.
    """
    assert key in MESSAGES, f"{step} expects {key}, which is not in the catalogue"
    template = MESSAGES[key][lang]
    literals = [text.strip() for text, _field, _spec, _conv
                in Formatter().parse(template) if text]
    assert any(len(piece) >= _min_fragment() for piece in literals), (
        f"{step}: {key} in {lang} is {template!r}, which has no literal piece "
        f"long enough to match on")


def test_every_step_script_is_covered_by_the_sweep() -> None:
    """`run_all_steps.py` must not silently stop covering a demo.

    A ninth Aufgabe added to `scripts/` without a row in the table would leave
    the regression sweep reporting success over a smaller project than the one
    being delivered. The table is read out of the file rather than imported:
    `scripts/` is not a package, and putting it on `sys.path` to run one
    assertion is the kind of hack `CLAUDE.md` forbids outright.
    """
    sweep = SCRIPTS / "run_all_steps.py"
    covered = {
        node.args[0].value
        for node in ast.walk(_tree(sweep))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and node.func.id == "Step"
        and node.args and isinstance(node.args[0], ast.Constant)
    }
    on_disk = {path.stem for path in SCRIPT_MODULES
               if path.stem.startswith("step")}
    assert covered == on_disk


# ---------------------------------------------------------------------------
# 2. language completeness
# ---------------------------------------------------------------------------

DYNAMIC_KEYS: Final[dict[str, str]] = {
    # key -> the module that builds it at runtime, so it never appears as a
    # literal anywhere. Each one is proved reachable by its own test below.
    "state.open": "blink.EyeState.message_key",
    "state.closing": "blink.EyeState.message_key",
    "state.closed": "blink.EyeState.message_key",
    "state.reopening": "blink.EyeState.message_key",
    "mouth.closed": "yawn.MouthState.message_key",
    "mouth.open": "yawn.MouthState.message_key",
    "mouth.closing": "yawn.MouthState.message_key",
    "ui.window_30": "ui/app.py, f'ui.window_{seconds}'",
    "ui.window_60": "ui/app.py, f'ui.window_{seconds}'",
    "fatigue.green": "fatigue.FatigueLevel.message_key",
    "fatigue.yellow": "fatigue.FatigueLevel.message_key",
    "fatigue.red": "fatigue.FatigueLevel.message_key",
    "fatigue.unknown": "fatigue.FatigueLevel.message_key",
}

RESERVED_KEYS: Final[dict[str, str]] = {
    # key -> why it is kept although nothing prints it.
    "camera.not_found": (
        "the catalogue's own worked example, in the module docstring and in "
        "tests/test_i18n.py; the runtime case is camera.open_failed"),
}


def _source_blob() -> str:
    parts = [path.read_text(encoding="utf-8") for path in ALL_MODULES
             if path.name != "i18n.py"]
    return "\n".join(parts)


SOURCE_BLOB: Final[str] = _source_blob()


@pytest.mark.parametrize("key", sorted(MESSAGES))
def test_every_catalogue_key_is_used_dynamic_or_reserved(key: str) -> None:
    """An unused key is dead weight a reader has to rule out one by one."""
    if key in DYNAMIC_KEYS or key in RESERVED_KEYS:
        return
    assert f'"{key}"' in SOURCE_BLOB or f"'{key}'" in SOURCE_BLOB, (
        f"{key} is printed nowhere. Use it, list it in DYNAMIC_KEYS with the "
        f"module that builds it, or in RESERVED_KEYS with a reason.")


@pytest.mark.parametrize("key", sorted(DYNAMIC_KEYS) + sorted(RESERVED_KEYS))
def test_a_key_excused_from_the_search_still_exists(key: str) -> None:
    """Otherwise the two lists above rot into a way of excusing typos."""
    assert key in MESSAGES
    assert all(MESSAGES[key].get(lang) for lang in LANGUAGES)


def test_every_eye_state_names_a_key_that_exists() -> None:
    """The `state.*` half of `DYNAMIC_KEYS`, proved instead of asserted."""
    built = {state.message_key for state in EyeState}
    assert built == {key for key in DYNAMIC_KEYS if key.startswith("state.")}
    assert built <= set(MESSAGES)


def test_every_mouth_state_names_a_key_that_exists() -> None:
    """The `mouth.*` states of `DYNAMIC_KEYS`, proved the same way."""
    from blinkdetect.yawn import MouthState

    built = {state.message_key for state in MouthState}
    assert built == {key for key in DYNAMIC_KEYS
                     if key.startswith("mouth.") and key != "mouth.state"}
    assert built <= set(MESSAGES)


def test_every_fatigue_level_has_translation_and_palette() -> None:
    from blinkdetect.fatigue import FatigueLevel, FATIGUE_PALETTE
    built = {level.message_key for level in FatigueLevel}
    assert built == {key for key in DYNAMIC_KEYS if key.startswith("fatigue.")}
    assert built <= set(MESSAGES)
    assert set(FATIGUE_PALETTE) == {level.value for level in FatigueLevel}


def test_every_perclos_window_offered_names_a_key_that_exists() -> None:
    """The `ui.window_*` half. A third radio button added to the toolbar
    without a caption would paint `<ui.window_90>` onto the deliverable."""
    pytest.importorskip("tkinter")
    from blinkdetect.ui.app import WINDOW_CHOICES

    built = {f"ui.window_{seconds}" for seconds in WINDOW_CHOICES}
    assert built == {key for key in DYNAMIC_KEYS if key.startswith("ui.window_")}
    assert built <= set(MESSAGES)


KEY_PREFIXES: Final[frozenset[str]] = frozenset(
    key.split(".", 1)[0] for key in MESSAGES)
_KEY_SHAPED: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)+$")


def _string_literals(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """Every string constant that is not a docstring.

    "Docstring" here includes the attribute docstrings this project uses
    heavily — a bare string statement after an assignment — which is why the
    filter is "the whole value of an expression statement" rather than
    `ast.get_docstring`.
    """
    documentation = {id(node.value) for node in ast.walk(tree)
                     if isinstance(node, ast.Expr)
                     and isinstance(node.value, ast.Constant)}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in documentation):
            yield node.lineno, node.value


def _interpolated(tree: ast.Module) -> set[int]:
    """Ids of the literal pieces of f-strings.

    `f"ui.window_{seconds}"` is not a key, it is half of one — the other half
    is a number known only at runtime. Whole keys built this way are listed in
    `DYNAMIC_KEYS` and proved reachable there; a fragment cannot be looked up.
    """
    return {id(piece)
            for node in ast.walk(tree) if isinstance(node, ast.JoinedStr)
            for piece in node.values if isinstance(piece, ast.Constant)}


@pytest.mark.parametrize("path", ALL_MODULES, ids=_relative)
def test_every_key_shaped_literal_is_a_key_that_exists(path: Path) -> None:
    """A mistyped key is invisible: `Translator` renders it as `<hud.fsp>`.

    Only literals whose first segment is a catalogue domain are checked, so
    `face_landmarker.task` and `blinkdetect.ui.app` are not mistaken for keys.
    """
    if path.name == "i18n.py":
        return
    tree = _tree(path)
    fragments = _interpolated(tree)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        if id(node) in fragments or not _KEY_SHAPED.match(node.value):
            continue
        if node.value.split(".", 1)[0] not in KEY_PREFIXES:
            continue
        assert node.value in MESSAGES, (
            f"{_relative(path)}:{node.lineno} uses {node.value!r}")


# ---------------------------------------------------------------------------
# 3. no stray sentences
# ---------------------------------------------------------------------------

SENTENCE_WORDS: Final[tuple[str, ...]] = (
    "kamera", "gesicht", "auge", "fehler", "blinzler", "detected", "failed")
_WORD: Final[dict[str, re.Pattern[str]]] = {
    word: re.compile(rf"\b{word}", re.IGNORECASE) for word in SENTENCE_WORDS}
_UMLAUT: Final[re.Pattern[str]] = re.compile(r"[äöüßÄÖÜ]")


@pytest.mark.parametrize("path", ALL_MODULES, ids=_relative)
def test_no_user_facing_sentence_lives_outside_the_catalogue(path: Path) -> None:
    """German and English text belongs in `i18n.py`, in both languages.

    A sentence written straight into a module is the failure this whole layer
    exists to prevent: it appears in one language only, in a deliverable that
    ships in two.
    """
    if path.name == "i18n.py":
        return
    for lineno, text in _string_literals(_tree(path)):
        if _KEY_SHAPED.match(text):
            continue
        found = [word for word, pattern in _WORD.items() if pattern.search(text)]
        if _UMLAUT.search(text):
            found.append("umlaut")
        assert not found, (
            f"{_relative(path)}:{lineno} contains {found}: {text!r}")


# ---------------------------------------------------------------------------
# 4. every threshold traces back to config.Settings
# ---------------------------------------------------------------------------

UNIT_FLOATS: Final[frozenset[float]] = frozenset({
    0.0, 1.0, 2.0,      # arithmetic identities and midpoints
    0.5,                # a half: (start + end) / 2, relx of a centred widget
    60.0, 100.0, 1000.0,  # seconds per minute, per cent, milliseconds
})

PRESENTATION_FLOATS: Final[dict[str, float]] = {
    # file -> the one value it is allowed to spell out inline, because it
    # decides how something looks and never what is measured.
    "src/blinkdetect/overlay.py": 0.45,   # eye-label background opacity
    "src/blinkdetect/ui/app.py": 0.01,    # deadband before rescaling a frame
}


def _written_down(node: ast.AST) -> set[int]:
    """Ids of the float literals in `node` that are *written*, not computed.

    Descends only through shapes that keep a number a number: a sign, a
    literal container, a container constructor such as
    `np.array([...], dtype=np.float64)`. It stops at the first arithmetic,
    name or attribute, so `0.2 * SPAN` yields nothing — that `0.2` is an
    operand in an expression, and naming the expression's result does not name
    it.
    """
    if isinstance(node, ast.Constant):
        return {id(node)} if isinstance(node.value, float) else set()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _written_down(node.operand)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return set().union(*(_written_down(item) for item in node.elts)) \
            if node.elts else set()
    if isinstance(node, ast.Dict):
        parts = [_written_down(value) for value in node.values]
        parts += [_written_down(key) for key in node.keys if key is not None]
        return set().union(*parts) if parts else set()
    if isinstance(node, ast.Call):
        parts = [_written_down(argument) for argument in node.args]
        parts += [_written_down(keyword.value) for keyword in node.keywords]
        return set().union(*parts) if parts else set()
    return set()


def _named_floats(tree: ast.Module) -> set[int]:
    """Ids of the float literals that already carry a name.

    Two shapes qualify, and only these two, because only these two put the
    number where a reader looking for it will find it:

    * the value of a binding whose target is a plain name — `T_OPEN = 0.55`,
      `MODEL_POINTS = np.array([...])`, a dataclass field's default;
    * a parameter default — `def draw(..., alpha: float = 0.55)`, which is
      part of the signature and therefore of the documentation.

    Everything else is a number typed into an expression, which is what this
    section forbids.
    """
    named: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.value is not None:
            if all(isinstance(target, ast.Name) for target in node.targets):
                named |= _written_down(node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name):
                named |= _written_down(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for default in list(node.args.defaults) + list(node.args.kw_defaults):
                if default is not None:
                    named |= _written_down(default)
    return named


@pytest.mark.parametrize("path", CORE_MODULES, ids=_relative)
def test_no_unnamed_number_decides_anything_in_the_core(path: Path) -> None:
    """Thresholds live in `config.py`; constants live at module level, named.

    A float typed into the middle of an expression is the one kind of value
    that cannot be reviewed, cannot be changed from a settings file and cannot
    be found again. The whole module is inspected, not only its function
    bodies: `LIMIT = 0.2 * SPAN` written at module scope names `LIMIT` and
    leaves `0.2` exactly as anonymous as it would be inside a function.
    """
    if _relative(path) == "src/blinkdetect/config.py":
        return  # this module *is* the table of thresholds
    allowed = set(UNIT_FLOATS)
    permitted = PRESENTATION_FLOATS.get(_relative(path))
    if permitted is not None:
        allowed.add(permitted)

    tree = _tree(path)
    named = _named_floats(tree)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant)
                and isinstance(node.value, float)):
            continue
        if id(node) in named or node.value in allowed:
            continue
        raise AssertionError(
            f"{_relative(path)}:{node.lineno} decides on {node.value} "
            f"without naming it")


def test_no_setting_is_expressed_in_frames() -> None:
    """Milliseconds, never frame counts — the rule the prototype lives on.

    At 12 FPS a frame is 83 ms and at 30 FPS it is 33 ms, so a threshold of
    "two frames" means two different things in bright and in dim light. Every
    duration is therefore named in its unit, and the naming is what this test
    checks: a field called `min_closed_frames` could not pass it.
    """
    durations = [(name, getattr(BlinkSettings(), name))
                 for name in vars(BlinkSettings()) if not name.startswith("_")]
    for name, _value in durations:
        assert name.endswith("_ms"), f"blink.{name} is not named in milliseconds"
    assert PerclosSettings().window_s == 60.0
    assert all(not name.endswith(("_frames", "_frame"))
               for name in vars(Settings().signal))


COUNTED_IN_SAMPLES: Final[dict[str, str]] = {
    "signal.median_window": (
        "a filter length, not a duration: three samples is three samples "
        "whatever the frame rate, and lengthening it would remove short "
        "blinks rather than time them"),
    "csv.sample_every_n": (
        "thins the export only; the computation still sees every frame"),
    "fatigue.min_blinks": "minimum event count for blink statistics, not a frame duration",
}


def test_the_only_two_values_counted_in_samples_are_the_documented_ones() -> None:
    """A guard on the rule above rather than a restatement of it.

    Two settings are integers over frames instead of durations. Both are
    deliberate and neither is a threshold — this pins them, so a third one
    cannot appear quietly.
    """
    settings = Settings()
    counted = {
        f"{group}.{name}"
        for group in vars(settings)
        for name, value in vars(getattr(settings, group)).items()
        if isinstance(value, int) and not isinstance(value, bool)
        and not name.startswith("_")
    }
    # `camera.index`, `camera.width` and `camera.height` describe the device,
    # not the signal, and are excluded by name rather than by type.
    counted -= {"camera.index", "camera.width", "camera.height"}
    assert counted == set(COUNTED_IN_SAMPLES)


# ---------------------------------------------------------------------------
# 5. clean shutdown
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_a_stopped_capture_leaves_no_thread_and_no_open_file(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopping mid-clip must release everything, not only at the end of one.

    `tests/test_worker.py` proves this against stubs, which is the right place
    for it. What that cannot prove is that a *real* `VideoFileSource` around a
    real `cv2.VideoCapture` is closed as well — the object is not tracked by
    the garbage collector, so it has to be caught on its way out.
    """
    if not CLIP.exists():
        pytest.skip(f"reference clip missing: {CLIP}")

    from blinkdetect import worker as worker_module
    from blinkdetect.worker import CaptureWorker

    opened: list[object] = []
    real_open = worker_module.open_source

    def remember(*args: object, **kwargs: object) -> object:
        source = real_open(*args, **kwargs)
        opened.append(source)
        return source

    monkeypatch.setattr(worker_module, "open_source", remember)

    before = {thread.ident for thread in threading.enumerate()}
    worker = CaptureWorker(Settings(), source_spec=str(CLIP))
    worker.start()
    deadline = time.perf_counter() + OPEN_TIMEOUT_S
    measured = False
    while not measured and time.perf_counter() < deadline:
        update = worker.latest()
        measured = update is not None and update.metrics is not None
        time.sleep(0.01)
    worker.stop()

    assert measured, "the worker produced no measurement to interrupt"

    assert worker.running is False
    leftover = [thread.name for thread in threading.enumerate()
                if thread.ident not in before]
    assert leftover == [], f"threads still alive: {leftover}"
    assert opened, "the worker never opened a source"
    assert opened[0]._capture.isOpened() is False  # noqa: SLF001
