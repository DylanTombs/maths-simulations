import pytest

from mathsims.__main__ import main
from mathsims.registry import SIMULATIONS
from mathsims.render import save


def test_list_prints_every_simulation(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in SIMULATIONS)


def test_unknown_name_exits_2_with_choices(capsys):
    assert main(["render", "nope"]) == 2
    err = capsys.readouterr().err
    assert "nope" in err and "lorenz" in err


@pytest.mark.parametrize("name", list(SIMULATIONS))
def test_every_simulation_renders_fast(tmp_path, name):
    assert main(["render", name, "--fast", "--out", str(tmp_path)]) == 0
    assert (tmp_path / f"{name}.mp4").stat().st_size > 0


def test_render_all_expands(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("mathsims.__main__.save", lambda anim, path, fps: seen.append(path))
    monkeypatch.setattr(
        "mathsims.__main__.SIMULATIONS",
        {
            k: v.__class__(v.name, v.title, v.description, lambda fast: None)
            for k, v in SIMULATIONS.items()
        },
    )
    assert main(["render", "all", "--out", str(tmp_path)]) == 0
    assert len(seen) == len(SIMULATIONS)


def test_save_rejects_non_mp4(tmp_path):
    with pytest.raises(ValueError, match="mp4"):
        save(None, tmp_path / "x.gif")


def test_save_rejects_bad_fps(tmp_path):
    with pytest.raises(ValueError, match="fps"):
        save(None, tmp_path / "x.mp4", fps=0)
