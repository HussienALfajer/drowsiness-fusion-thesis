"""The thesis text may only contain numbers that come from the results."""
from __future__ import annotations

from pathlib import Path

import pytest

from drowsyfusion import reproduce, thesis


@pytest.fixture(scope="module")
def values() -> dict[str, str]:
    return thesis.collect()


@pytest.mark.videos
def test_the_thesis_text_is_clean(values):
    assert thesis.check_text(known=values) == []


@pytest.mark.videos
def test_the_generated_assets_are_current(values, tmp_path):
    """Results that change without a new `thesis-assets` run would leave the
    PDF with old numbers."""
    thesis.write_assets(tmp_path)
    for new in tmp_path.iterdir():
        assert (thesis.OUT / new.name).read_text(encoding="utf-8") == new.read_text(encoding="utf-8"), new.name


@pytest.mark.parametrize("text", ["Der Wert ist 0,79.", "etwa 30 Aufnahmen", "ein Wert von $0{,}79$", r"\textbf{12} Punkte"])
def test_a_typed_number_is_found(text):
    assert thesis.prose_digits(text)


@pytest.mark.parametrize("text", [r"\Z{CmpLinearAuc} und \lit{0,5}", "RQ1 und R4", "$p=2$", r"\cref{tab:x1}", "% 0,79",
                                  r"\begin{equation}x=0{,}35\end{equation}", r"$s\in[0,1]$",
                                  r"\begin{description}[leftmargin=1.2cm]"])
def test_covered_digits_are_accepted(text):
    assert thesis.prose_digits(text) == []


def _write(root: Path, text: str, bib: str = "") -> None:
    (root / "chapters").mkdir()
    (root / "chapters" / "a.tex").write_text(text, encoding="utf-8")
    (root / "references.bib").write_text(bib, encoding="utf-8")


def test_unknown_numbers_and_citations_are_reported(tmp_path):
    _write(tmp_path, r"\Z{Nope} \Z{Empty} \parencite{known,missing}",
           "@article{known,\n  title = {A}\n}\n\n@article{unused,\n  doi = {10.1/x}\n}\n")
    problems = "\n".join(thesis.check_text(tmp_path, {"Empty": "--"}))
    for expected in ("unknown number Nope", "Empty has no value", "missing is cited", "unused is never cited",
                     "known has neither DOI nor URL"):
        assert expected in problems


def test_every_experiment_of_the_thesis_has_a_config():
    assert all(reproduce.config_path(n).is_file() for n in reproduce.EXPERIMENTS + reproduce.AFTERWARDS)


def test_a_failed_step_names_the_command():
    with pytest.raises(reproduce.StepFailed, match="drowsyfusion run"):
        reproduce._command("run", "experiments/does-not-exist.json")
