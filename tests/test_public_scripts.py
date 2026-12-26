import hashlib
import io
import json
import runpy
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from reliable_tool_calling_lora.evaluation import case_to_record

ROOT = Path(__file__).resolve().parents[1]


def test_replay_runs_every_setting_once_without_rewriting_archive(tmp_path, monkeypatch):
    namespace = runpy.run_path(str(ROOT / "scripts/replay_balanced.py"))
    main = namespace["main"]
    monkeypatch.setitem(main.__globals__, "verify_archive", lambda root: None)
    jobs = []

    def fake_inference(cases, output, **options):
        jobs.append((output.parent.name, output.name, len(cases), options))
        output.mkdir(parents=True)
        (output / "cases.jsonl").write_text(
            "".join(json.dumps(case_to_record(case)) + "\n" for case in cases)
        )
        (output / "predictions.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "id": case.id,
                        "raw_output": json.dumps(case.reference_call),
                    }
                )
                + "\n"
                for case in cases
            )
        )

    monkeypatch.setitem(main.__globals__, "run_inference", fake_inference)
    monkeypatch.chdir(ROOT)
    output = tmp_path / "replay"
    monkeypatch.setattr(sys, "argv", ["replay_balanced.py", "--output", str(output)])
    assert main() == 0
    assert len(jobs) == 24 and sum(job[2] for job in jobs) == 1600
    assert len({(job[0], job[1]) for job in jobs}) == 24
    for setting, _, _, options in jobs:
        assert len(options["demonstrations"]) == (5 if setting == "few-shot" else 0)
        assert options["seed"] == 0 and options["max_new_tokens"] == 256
        assert options["context_limit"] == 8192
        if setting.startswith(("original", "balanced")):
            kind, _, seed = setting.split("-")
            assert options["adapter"] == ROOT / f"adapters/{kind}/seed-{seed}"
        else:
            assert options["adapter"] is None
    saved = json.loads((output / "summary.json").read_text())
    assert len(saved["runs"]) == 24
    with pytest.raises(SystemExit, match="2"):
        main()


def test_replay_failure_never_writes_success_summary(tmp_path, monkeypatch, capsys):
    main = runpy.run_path(str(ROOT / "scripts/replay_balanced.py"))["main"]
    monkeypatch.setitem(main.__globals__, "verify_archive", lambda root: None)

    def failure(*args, **kwargs):
        raise RuntimeError("fixture generation failure")

    monkeypatch.setitem(main.__globals__, "run_inference", failure)
    monkeypatch.chdir(ROOT)
    output = tmp_path / "failed"
    monkeypatch.setattr(sys, "argv", ["replay_balanced.py", "--output", str(output)])
    assert main() == 2
    assert not (output / "summary.json").exists()
    assert "fixture generation failure" in capsys.readouterr().err


@pytest.mark.parametrize("valid", [True, False])
def test_retail_download_checks_content_before_use(tmp_path, monkeypatch, valid):
    main = runpy.run_path(str(ROOT / "scripts/download_retail.py"))["main"]
    payload = b"fixture workbook, not real customer data"
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as bundle:
        bundle.writestr("Online Retail.xlsx", payload)
    archive = buffer.getvalue()
    monkeypatch.setitem(main.__globals__, "__file__", str(tmp_path / "scripts/download_retail.py"))
    monkeypatch.setitem(main.__globals__, "urlopen", lambda *args, **kwargs: io.BytesIO(archive))
    monkeypatch.setitem(main.__globals__, "ZIP_SHA256", hashlib.sha256(archive).hexdigest())
    monkeypatch.setitem(
        main.__globals__, "XLSX_SHA256", hashlib.sha256(payload).hexdigest() if valid else "wrong"
    )
    if valid:
        main()
        assert (tmp_path / "data/uci-retail-v1/source/Online Retail.xlsx").read_bytes() == payload
        with pytest.raises(FileExistsError):
            main()
    else:
        with pytest.raises(ValueError, match="workbook checksum mismatch"):
            main()
