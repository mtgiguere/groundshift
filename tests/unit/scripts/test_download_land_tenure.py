"""National land tenure insecurity from Prindex round two microdata.

Prindex (prindex.net) asks adults how likely they are to lose the right to
use their home or other property against their will in the next five years;
"likely" or "very likely" about at least one property is insecure
(allprop_security 0). The national share is the weighted share of all adults
(PRINDEX_WT), "don't know" included in the denominator: that reproduces
Prindex's published figures (tests/integration/test_prindex_real_data.py).
"""

import json
import zipfile

import pandas as pd
import pytest

from scripts.ingest.download_land_tenure import (
    PRINDEX_URL,
    insecure_share,
    national_shares,
    write_national_shares,
)


def _rows(*rows):
    cols = ["ISO_Alpha_3_code", "age_18_plus", "allprop_security", "PRINDEX_WT"]
    return pd.DataFrame(rows, columns=cols).astype(str)


class TestInsecureShare:
    def test_is_the_weighted_share_who_feel_insecure(self):
        frame = _rows(("ETH", "1", "0", "3.0"), ("ETH", "1", "1", "1.0"))
        assert insecure_share(frame) == pytest.approx(0.75)

    def test_dont_know_counts_in_the_denominator(self):
        # Prindex reports insecure adults as a share of all adults.
        frame = _rows(("ETH", "1", "0", "1.0"), ("ETH", "1", "2", "1.0"))
        assert insecure_share(frame) == pytest.approx(0.5)

    def test_only_adults_count(self):
        # Round two's Gallup data includes 15-17 year olds (age_18_plus 0) and
        # refusals (100); Prindex reports adults 18 and over.
        frame = _rows(
            ("ETH", "1", "1", "1.0"), ("ETH", "0", "0", "5.0"), ("ETH", "100", "0", "5.0")
        )
        assert insecure_share(frame) == pytest.approx(0.0)

    def test_rows_without_a_security_answer_do_not_count(self):
        frame = _rows(("ETH", "1", "0", "1.0"), ("ETH", "1", "", "9.0"))
        assert insecure_share(frame) == pytest.approx(1.0)

    def test_another_weight_can_be_named(self):
        frame = _rows(("ETH", "1", "0", "1.0"), ("ETH", "1", "1", "1.0"))
        frame["PRINDEX_WT_global"] = ["3.0", "1.0"]
        assert insecure_share(frame, weight="PRINDEX_WT_global") == pytest.approx(0.75)


class TestNationalShares:
    def test_one_entry_per_country_with_its_adults_surveyed(self):
        frame = _rows(
            ("ETH", "1", "0", "1.0"),
            ("ETH", "1", "1", "1.0"),
            ("ETH", "0", "0", "1.0"),
            ("COL", "1", "1", "1.0"),
        )
        assert national_shares(frame) == {
            "ETH": {"insecure": pytest.approx(0.5), "adults": 2},
            "COL": {"insecure": pytest.approx(0.0), "adults": 1},
        }


class TestWriteNationalShares:
    def test_writes_the_shares_with_their_source(self, tmp_path):
        zip_path = tmp_path / "prindex.zip"
        csv = "ISO_Alpha_3_code,age_18_plus,allprop_security,PRINDEX_WT,other\n" + (
            "ETH,1,0,1.0,x\nETH,1,1,3.0,x\n"
        )
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("20240910_public_R2.csv", csv)

        out = write_national_shares(zip_path, tmp_path / "prindex_2024_national.json")

        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["countries"] == {"ETH": {"insecure": 0.25, "adults": 2}}
        assert data["source"].startswith("Prindex round two (2023-2024)")
        assert data["url"] == PRINDEX_URL
        assert data["license"] == "CC BY-NC 4.0"


def test_the_download_is_https():
    assert PRINDEX_URL.startswith("https://www.prindex.net/")


class TestDownload:
    """Prindex's link redirects to its own storage; every hop must be https."""

    class _Response:
        def __init__(self, final_url: str, body: bytes = b"zip bytes") -> None:
            self._final_url = final_url
            self._body = body

        def geturl(self) -> str:
            return self._final_url

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> None:
            return None

    def test_saves_the_file_when_it_stays_on_https(self, tmp_path, monkeypatch):
        from scripts.ingest import download_land_tenure as module

        monkeypatch.setattr(
            module, "_open", lambda url: self._Response("https://storage.example/prindex.zip")
        )
        path = module.download(tmp_path / "prindex.zip")
        assert path.read_bytes() == b"zip bytes"

    def test_refuses_a_file_that_ended_up_off_https(self, tmp_path, monkeypatch):
        from scripts.ingest import download_land_tenure as module

        monkeypatch.setattr(
            module, "_open", lambda url: self._Response("http://storage.example/prindex.zip")
        )
        with pytest.raises(OSError, match="https"):
            module.download(tmp_path / "prindex.zip")
        assert not (tmp_path / "prindex.zip").exists()

    def test_a_redirect_to_http_is_refused_before_it_is_followed(self):
        import urllib.request

        from scripts.ingest.download_land_tenure import _HttpsOnlyRedirect

        request = urllib.request.Request(PRINDEX_URL)
        with pytest.raises(OSError, match="https"):
            _HttpsOnlyRedirect().redirect_request(
                request, None, 302, "Found", {}, "http://storage.example/prindex.zip"
            )

    def test_a_redirect_to_https_is_followed(self):
        import urllib.request

        from scripts.ingest.download_land_tenure import _HttpsOnlyRedirect

        request = urllib.request.Request(PRINDEX_URL)
        followed = _HttpsOnlyRedirect().redirect_request(
            request, None, 302, "Found", {}, "https://storage.example/prindex.zip"
        )
        assert followed.full_url == "https://storage.example/prindex.zip"


def test_the_request_names_the_tool(monkeypatch):
    # prindex.net refuses Python's default user agent (HTTP 403); the request
    # says plainly what is asking.
    from scripts.ingest import download_land_tenure as module

    seen = {}

    class _Opener:
        def open(self, request, timeout):
            seen["agent"] = request.get_header("User-agent")
            seen["url"] = request.full_url
            return None

    monkeypatch.setattr(module.urllib.request, "build_opener", lambda *handlers: _Opener())
    module._open(PRINDEX_URL)
    assert seen == {"agent": "groundshift-ingest", "url": PRINDEX_URL}
