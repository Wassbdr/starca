"""The results manifest must notice a changed or missing artifact."""

import json

import pytest

from rca_pipeline import provenance


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "results_transmission").mkdir()
    (tmp_path / "score.json").write_text('{"ac1": 0.5, "invocations": ["make bench"]}')
    monkeypatch.setattr(
        provenance,
        "ARTIFACTS",
        [{"path": "score.json", "status": "generated", "generation_command": "make bench"}],
    )
    assert provenance.main(["build", "--repo-root", str(tmp_path)]) == 0
    return tmp_path


def test_a_fresh_manifest_verifies(repo, capsys):
    manifest = json.loads((repo / provenance.MANIFEST).read_text())
    assert manifest["artifacts"][0]["invocations"] == ["make bench"]
    assert provenance.main(["verify", "--repo-root", str(repo)]) == 0
    assert "1/1 artifacts match" in capsys.readouterr().out


def test_an_edited_artifact_is_reported(repo, capsys):
    (repo / "score.json").write_text('{"ac1": 0.9}')
    assert provenance.main(["verify", "--repo-root", str(repo)]) == 1
    assert "BAD  score.json" in capsys.readouterr().out


def test_a_missing_artifact_is_reported(repo, capsys):
    (repo / "score.json").unlink()
    assert provenance.main(["verify", "--repo-root", str(repo)]) == 1
    assert "score.json: file missing" in capsys.readouterr().out


def test_an_edited_manifest_is_reported(repo, capsys):
    path = repo / provenance.MANIFEST
    path.write_text(path.read_text().replace("make bench", "make up"))
    assert provenance.main(["verify", "--repo-root", str(repo)]) == 1
    assert "(self-checksum)" in capsys.readouterr().out


def test_build_refuses_a_missing_artifact(repo):
    (repo / "score.json").unlink()
    with pytest.raises(SystemExit, match="artifact missing"):
        provenance.build(repo)
