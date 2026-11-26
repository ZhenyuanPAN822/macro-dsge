"""Downloads keep going with cached copies when a site fails."""

import os
import time

import pytest

from macro_dsge.data import sources
from macro_dsge.data.sources import SeriesSpec


def test_failed_downloads_fall_back_to_cache_and_stop_hammering_a_site(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "RAW_DIR", tmp_path)
    cached = tmp_path / "fred" / "A.csv"
    cached.parent.mkdir(parents=True)
    cached.write_text("old", encoding="utf-8")
    old = time.time() - 3 * 3600
    os.utime(cached, (old, old))

    attempts = []

    def fake_download(url, dest, **kw):
        attempts.append(url)
        if "stlouisfed" in url:
            raise RuntimeError("download failed: offline")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("new", encoding="utf-8")
        return dest

    monkeypatch.setattr(sources, "_download", fake_download)
    specs = {sid: SeriesSpec(id=sid, provider="fred", freq="M", desc="") for sid in ("A", "B", "C")}
    specs["SVENY10"] = SeriesSpec(id="SVENY10", provider="gsw", freq="D", desc="", column="SVENY10")
    log = sources.fetch_all(specs)

    assert sum("stlouisfed" in u for u in attempts) == 2          # third FRED file not attempted
    assert cached.read_text(encoding="utf-8") == "old"            # cached copy kept
    failures = {f["file"]: f for f in sources.fetch_failures(log)}
    assert set(failures) == {"fred/A.csv", "fred/B.csv", "fred/C.csv"}
    assert failures["fred/A.csv"]["using_cache"] is True
    assert failures["fred/B.csv"]["using_cache"] is False
    assert failures["fred/C.csv"]["error"].startswith("skipped")
    assert "error" not in log["gsw/feds200628.csv"]
    assert (tmp_path / "fetch_log.json").exists()


def test_fresh_files_are_not_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "RAW_DIR", tmp_path)
    f = tmp_path / "fred" / "A.csv"
    f.parent.mkdir(parents=True)
    f.write_text("x", encoding="utf-8")
    monkeypatch.setattr(sources, "_download", lambda *a, **k: pytest.fail("should use the cache"))
    log = sources.fetch_all({"A": SeriesSpec(id="A", provider="fred", freq="M", desc="")})
    assert sources.fetch_failures(log) == []
