"""The follow-up must never archive unfinished or corrupted checkpoints."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def archive_function():
    path = Path(__file__).parents[1] / "tools/rits_training_followup.py"
    spec = importlib.util.spec_from_file_location("rits_followup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.archive_checkpoint


@pytest.mark.parametrize("failure", [None, "hash", "epoch", "step", "functional"])
def test_archive_requires_completed_verified_training(tmp_path, failure):
    download, archive = tmp_path / "download", tmp_path / "archive"
    download.mkdir()
    (download / "last.ckpt").write_bytes(b"synthetic-checkpoint")
    checkpoint = {"epoch": 499, "global_step": 11000,
                  "sha256": hashlib.sha256(b"synthetic-checkpoint").hexdigest()}
    functional = {"status": "passed", "structures": 16}
    if failure == "hash":
        checkpoint["sha256"] = "0" * 64
    if failure == "epoch":
        checkpoint["epoch"] = 498
    if failure == "step":
        checkpoint["global_step"] = 10999
    if failure == "functional":
        functional["status"] = "failed"
    (download / "final-checkpoint.json").write_text(json.dumps(checkpoint))
    (download / "finetuned-report.json").write_text(json.dumps(functional))
    (download / "resolved-config.yaml").write_text("fixture: true\n")
    (download / "runtime.json").write_text("{}\n")
    function = archive_function()
    if failure:
        with pytest.raises(ValueError):
            function(download, archive, 499, 11000, {})
        assert not archive.exists()
    else:
        result = function(download, archive, 499, 11000, {"source_revision": "fixture"})
        assert result["checkpoint_sha256"] == checkpoint["sha256"]
        assert (archive / "gt_full_stereo_fixed.ckpt").read_bytes() == b"synthetic-checkpoint"
        with pytest.raises(FileExistsError):
            function(download, archive, 499, 11000, {})
        assert (archive / "manifest.json").exists()
