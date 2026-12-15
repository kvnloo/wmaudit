import json
import subprocess
import sys
from pathlib import Path

import pytest

from wmaudit import audit
from wmaudit.benchmarks.locks import Locks
from wmaudit.cli import main


def leaky(seed):
    """A benchmark of the user's own, found by its import path."""
    return Locks(seed, recorded=0.8, notches=8)


def test_report_for_a_benchmark_by_import_path(capsys):
    main([f"{__name__}:leaky", "--runs", "2"])
    report = capsys.readouterr().out
    assert "| Lookup (state) | 80.0% | 73.9 to 85.0 |" in report
    assert "| Recorded solutions | **flag** | The training data contains a solution to 80.0% of tasks. |" in report
    assert "| Ceiling | ok | The best known policy solves 100.0%. |" in report


def test_installed_command_finds_a_module_in_the_current_folder(tmp_path):
    (tmp_path / "mine.py").write_text("from wmaudit.benchmarks.locks import Locks as make\n")
    command = Path(sys.executable).parent / "wmaudit"
    done = subprocess.run([command, "mine:make", "--runs", "1"], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "## locks" in done.stdout


def test_files_with_published_scores(tmp_path, capsys):
    scores, out = tmp_path / "scores.json", tmp_path / "new" / "v0.1"
    scores.write_text(json.dumps({"tasks": 100, "solved": {"locks": {"memory": 80, "weak": 10, "useless": 0}}}))
    main([f"{__name__}:leaky", "--runs", "1", "--sizes", "40", "9999", "--scores", str(scores), "--out", str(out)])
    assert capsys.readouterr().out == "locks: lookup, recorded solutions, number of tasks\n"
    report = (tmp_path / "new" / "v0.1.md").read_text()
    assert "| memory | 80% | +80 points, better (p < 0.001) | +0 points, unclear (p = 1) |" in report
    assert "| weak | 10% | +10 points, better (p = 0.0031) | -70 points, worse (p < 0.001) |" in report
    assert "| useless | 0% | +0 points, unclear (p = 1) | -80 points, worse (p < 0.001) |" in report
    assert "| Against random actions | 2 | 1 | 0 |" in report
    assert "| Against lookup (state) | 0 | 1 | 2 |" in report
    assert "| 40 | 40.0% |" in report and "9,999" not in report
    data = json.loads((tmp_path / "new" / "v0.1.json").read_text())
    assert data["results"][0]["recorded"] == 80


def leaked(seed):
    """Half of the tasks are cut from training episodes, and the other half open with zeros."""
    return Locks(seed, leaked=0.5, plain=0.5, notches=8)


def test_models_are_compared_with_policies_that_saw_as_much(tmp_path, capsys):
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"tasks": 100, "solved": {"locks": {"model": 50}}}))
    main([f"{__name__}:leaked", "--runs", "1", "--scores", str(scores)])
    report = capsys.readouterr().out
    assert "| Lookup (state, own episode hidden) | 0.0% |" in report
    assert "| Lookup with planning (state, own episode hidden) | 0.0% |" in report
    header = "| Model | Solved | Against random actions, 0.0% | Against straight to the goal, 50.0% | "
    assert header + "Against lookup (state), 50.0% | Against lookup with planning (state), 50.0% |\n" in report


def test_scores_task_by_task(tmp_path, capsys):
    """A model that solves the tasks of the lookup but 8 does worse than the lookup, which only a test task by task
    can tell. Without the same tasks, the comparison falls back on Fisher's test."""
    lookup = audit(leaky, [1, 2]).outcomes["lookup (state)"]
    worse = lookup.replace("1", "0", 8)
    scores = tmp_path / "scores.json"
    published = {"tasks": 200, "seeds": [1, 2], "solved": {"locks": {"worse": worse.count("1")}}}
    scores.write_text(json.dumps({**published, "outcomes": {"locks": {"worse": worse}}}))
    main([f"{__name__}:leaky", "--seeds", "1", "2", "--scores", str(scores)])
    report = capsys.readouterr().out
    assert "| worse | 76% | +76 points, better (p < 0.001) | -4 points, worse (p = 0.0078) |" in report
    assert "in McNemar's exact test, which compares them task by task on the same tasks" in report
    assert "Published model scores, on the 200 tasks of this audit (seeds 1 and 2), compared task by task:" in report
    main([f"{__name__}:leaky", "--runs", "2", "--scores", str(scores)])
    output = capsys.readouterr()
    assert "| worse | 76% | +76 points, better (p < 0.001) | -4 points, unclear (p = 0.4" in output.out
    assert "To compare task by task, audit the same tasks: --seeds 1 2" in output.err


def test_the_report_says_which_comparisons_are_corrected_together(tmp_path, capsys):
    """Only one of the two benchmarks can head straight for the goal, so that row compares two scores, not four."""
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"tasks": 100, "solved": {"locks": {"good": 90, "bad": 10}}}))
    main([f"{__name__}:leaked", "--runs", "1", "--scores", str(scores)])
    assert "after Holm's correction for 2 comparisons:" in capsys.readouterr().out
    main([f"{__name__}:leaky", f"{__name__}:leaked", "--runs", "1", "--scores", str(scores)])
    assert "after Holm's correction for all comparisons in the same row:" in capsys.readouterr().out


def test_scores_for_another_benchmark_give_a_warning(tmp_path, capsys):
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"tasks": 100, "solved": {"lock": {"typo": 3}}}))
    main(["locks", "--runs", "1", "--scores", str(scores)])
    assert "has no scores for locks" in capsys.readouterr().err


BAD_SCORES = [
    '{"tasks": 50}',
    '{"tasks": 50, "solved": {"locks": {"impossible": 51}}}',
    "no json",
    '{"tasks": 2, "solved": {"locks": {"m": 1}}, "outcomes": {"locks": {"m": "10"}}}',
    '{"tasks": 2, "seeds": [0], "solved": {"locks": {"m": 1}}, "outcomes": {"locks": {"m": "1"}}}',
    '{"tasks": 2, "seeds": [0], "solved": {"locks": {"m": 2}}, "outcomes": {"locks": {"m": "10"}}}',
]


@pytest.mark.parametrize("content", BAD_SCORES)
def test_mistakes_in_the_scores_show_before_the_audit(content, tmp_path, capsys):
    scores = tmp_path / "scores.json"
    scores.write_text(content)
    with pytest.raises(SystemExit):
        main(["locks", "--scores", str(scores)])
    assert "error:" in capsys.readouterr().err


MISTAKES = [
    ["nothing"],
    ["tworoom-from-10"],
    ["tworoom-clear-hard"],
    ["grid9-l3-far"],
    ["no.such.module:make"],
    [f"{__name__}:absent"],
    ["locks", "--runs", "0"],
    ["locks", "--runs", "2", "--seeds", "1", "2"],
    ["locks", "--seeds", "1", "1"],
]


@pytest.mark.parametrize("arguments", MISTAKES)
def test_mistakes_are_explained(arguments, capsys):
    with pytest.raises(SystemExit):
        main(arguments)
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name, extra, package",
    [
        ("grid9-l0", "grid9", "cleanjepa.worlds"),
        ("cube-50-100", "cube", "mujoco"),
        ("pusht", "pusht", "pymunk"),
        ("reacher", "reacher", "mujoco"),
    ],
)
def test_a_missing_package_says_how_to_install_it(name, extra, package, monkeypatch, capsys):
    monkeypatch.delitem(sys.modules, f"wmaudit.benchmarks.{extra}", raising=False)
    monkeypatch.setitem(sys.modules, package, None)  # Now importing it fails, as if it were not installed.
    with pytest.raises(SystemExit):
        main([name])
    assert f'pip install "wmaudit[{extra}]' in capsys.readouterr().err
