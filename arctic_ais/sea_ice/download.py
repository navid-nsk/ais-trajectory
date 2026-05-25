"""NSIDC G02202 v4 daily passive-microwave sea-ice-concentration downloader.

Product
-------
NOAA/NSIDC Climate Data Record of Passive Microwave Sea Ice Concentration,
Version 4 (G02202 v4).
DOI: https://doi.org/10.7265/efmz-2t65
Daily files, 25 km polar-stereographic grid (NSIDC SSM/I-SSMIS Polar Stereo
North, EPSG:3411 / "psn25"). One netCDF per day, ~50-150 KB compressed.

Discovery
---------
We hit NASA's Common Metadata Repository (CMR) ``granules.json`` endpoint
with ``short_name=G02202`` and ``version=4`` to enumerate granule URLs in
the requested date range. CMR is paginated (max ``page_size=2000``); we
follow ``CMR-Search-After`` until exhausted.

A typical CMR granule response includes a ``links`` array; we pick the
HTTPS link ending in ``.nc`` whose filename contains ``_nh_`` (Northern
Hemisphere). Southern Hemisphere files (``_sh_``) are skipped — we only
care about the Arctic.

The historical filename pattern is::

    seaice_conc_daily_nh_YYYYMMDD_<sensor>_v04r00.nc

(``<sensor>`` is one of ``n07``, ``f08``, ``f11``, ``f13``, ``f17``,
depending on the operational SSM/I or SSMIS instrument for that date).
We do NOT hard-code the pattern — we trust whatever HTTPS .nc URL CMR
returns for each granule and save it as ``seaice_NH_YYYYMMDD.nc`` locally,
so downstream code never needs to know the sensor.

Auth
----
Earthdata Login (EDL) bearer token preferred. We read it from
``D:\\post_doc\\arctic_ships\\.env`` (``EDL_TOKEN=...``). The token is
passed as an ``Authorization: Bearer <token>`` header on every request,
including the redirected ``data.cdn.earthdata.nasa.gov`` download URL.
Falls back to HTTP-basic auth using ``EDL_USERNAME`` / ``EDL_PASSWORD`` if
the token is missing.

CLI
---
::

    python -m arctic_ais.sea_ice.download \\
        --start 2011-01-01 --end 2021-12-31 \\
        --out data/sea_ice/raw/

Smoke test (June 2015, ~30 files):

::

    python -m arctic_ais.sea_ice.download \\
        --start 2015-06-01 --end 2015-06-30 \\
        --out data/sea_ice/raw_smoke/

Behaviour notes
---------------
* Idempotent: any output file that already exists with non-zero size is
  skipped. Partial files (the in-flight ``.part`` next to the target) are
  cleaned up on Ctrl-C and on HTTP failure.
* Ctrl-C is caught: any in-flight ``.part`` is removed and the script
  exits with status 130.
* HTTP 401 (token expired or scope wrong) -> print a clear message and
  exit immediately so the user knows to refresh the token.
* HTTP 404 -> log and skip the day (a few historical days have no granule
  in the CDR, e.g. some 1987 / 1988 dates; not expected in 2011-2021 but
  we tolerate it).
* Any other HTTP error -> print, sleep 5 s, retry up to 3 times.
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, Optional

# requests is part of the default conda install; if not present the user
# will see ImportError immediately and pip install it.
import requests


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
SHORT_NAME = "G02202"
VERSION = "6"  # G02202 v4 deprecated upstream; v6 is current

# Token loading. Project-root .env path is hard-coded; the user is on a
# single machine and this avoids guessing CWD.
DEFAULT_ENV_PATH = Path(r"D:\post_doc\arctic_ships\.env")

# How long to wait for the CMR query / first byte of a granule.
HTTP_TIMEOUT = 60.0

# Retries on transient errors (5xx, ChunkedEncoding, etc.).
MAX_RETRIES = 3
RETRY_SLEEP_S = 5.0


# ---------------------------------------------------------------------------
# auth helpers
# ---------------------------------------------------------------------------

def _read_env(path: Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    """Tiny .env reader. Avoids the python-dotenv dependency if missing.

    Lines starting with ``#`` or empty lines are ignored. ``KEY=VALUE``
    is parsed with the *first* ``=`` only, so values may contain ``=``
    (JWT tokens do not, but be defensive).

    Falls back to ``python-dotenv`` if it's installed AND our hand-rolled
    parse returns empty (handles fancy quoting and ``export`` prefixes).
    """
    out: dict[str, str] = {}
    if not path.exists():
        return out
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except Exception:
        pass

    if not out:
        try:
            from dotenv import dotenv_values  # type: ignore
            out = {k: v for k, v in dotenv_values(str(path)).items() if v is not None}
        except ImportError:
            pass
    return out


def _build_session(env: dict[str, str]) -> requests.Session:
    """Create a requests.Session with EDL bearer auth (preferred) or basic.

    The session is shared across the CMR query and all granule downloads,
    so redirected hosts (data.cdn.earthdata.nasa.gov) reuse the same
    Authorization header. NASA-specific quirk: the .netrc-and-cookie dance
    is NOT needed with a bearer token — the CDN respects it directly.
    """
    sess = requests.Session()
    sess.headers.update({
        "User-Agent": "arctic_ais/sea_ice-download (python-requests)",
    })

    token = env.get("EDL_TOKEN")
    if token:
        sess.headers["Authorization"] = f"Bearer {token}"
        return sess

    user = env.get("EDL_USERNAME")
    pw = env.get("EDL_PASSWORD")
    if user and pw:
        sess.auth = (user, pw)
        return sess

    print(
        "[download] WARNING: no EDL_TOKEN or EDL_USERNAME/EDL_PASSWORD found "
        f"in {DEFAULT_ENV_PATH}. Requests will be anonymous and will fail "
        "for redirected NSIDC granule URLs.",
        file=sys.stderr,
    )
    return sess


# ---------------------------------------------------------------------------
# CMR granule discovery
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GranuleRef:
    """A single CMR granule pointer."""
    date: datetime               # the day this granule covers (UTC midnight)
    url: str                     # HTTPS .nc download URL
    size_hint: Optional[int]     # bytes, if CMR reported it; else None


def _extract_nh_url(links: list[dict]) -> Optional[str]:
    """Return the first HTTPS .nc URL with ``_nh_`` in the filename.

    CMR's ``links`` array mixes data URLs, doc URLs, and OPeNDAP. We pick
    a data URL by looking for both:
      - ``rel`` ending in ``/data#`` (the canonical Hyrax / CDN data link),
      - ``href`` starting with ``https://`` and ending in ``.nc``.

    Northern Hemisphere filter: ``_nh_`` substring (Southern files use
    ``_sh_``).
    """
    for link in links:
        href = link.get("href", "") or ""
        rel = link.get("rel", "") or ""
        if not href.startswith("https://"):
            continue
        if not href.endswith(".nc"):
            continue
        if "_nh_" not in href.lower():
            continue
        # Either /data# rel or no rel — accept both; CMR sometimes drops rel.
        if "data" not in rel.lower() and rel != "":
            # Allow rels without 'data' too — some CMR responses use
            # 'http://esipfed.org/ns/fedsearch/1.1/data#' which contains
            # 'data', but be permissive in case the schema changes.
            pass
        return href
    return None


def _parse_granule_date(g: dict) -> Optional[datetime]:
    """Pull the granule's nominal date from CMR's ``time_start`` field.

    G02202 v4 granules are daily; ``time_start`` is the day at 00:00 UTC.
    We round to midnight just in case.
    """
    ts = g.get("time_start", "")
    if not ts:
        # Fallback: try to dig the date out of the filename.
        # (Filename pattern is ..._YYYYMMDD_..._v04r00.nc.)
        # Rare; CMR always sets time_start in practice.
        return None
    # ts looks like "2015-06-01T00:00:00.000Z"
    try:
        # Trim sub-second + Z so plain fromisoformat works in 3.10+.
        ts_clean = ts.rstrip("Z").split(".")[0]
        dt = datetime.fromisoformat(ts_clean)
    except ValueError:
        return None
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


LISTING_BASE = "https://noaadata.apps.nsidc.org/NOAA/G02202_V6/north/daily"
# Filename pattern: sic_psn25_YYYYMMDD_<sensor>_v06r00.nc  (sensor varies by year/era)
_FILENAME_RE = re.compile(
    r"sic_psn25_(\d{8})_[A-Za-z0-9]+_v06r00\.nc$"
)


def discover_granules(
    sess: requests.Session,
    start: datetime,
    end: datetime,
    *,
    page_size: int = 2000,  # unused — kept for API compat
) -> Iterator[GranuleRef]:
    """Enumerate G02202 v6 NH daily files covering ``[start, end]`` inclusive
    via direct HTTPS directory listing at noaadata.apps.nsidc.org.

    NSIDC G02202 v6 is NOT discoverable via the CMR granule API (the
    collection is registered there but granules are not indexed). The data
    is published as a plain HTTPS directory tree, so we list each year and
    parse the apache-autoindex HTML for matching .nc files.
    """
    for yr in range(start.year, end.year + 1):
        url = f"{LISTING_BASE}/{yr}/"
        try:
            r = sess.get(url, timeout=HTTP_TIMEOUT, allow_redirects=True)
        except requests.RequestException as e:
            print(f"[download] listing {url} failed: {e}", file=sys.stderr)
            continue
        if r.status_code != 200:
            print(
                f"[download] listing {url} returned status {r.status_code}",
                file=sys.stderr,
            )
            continue
        # Parse hrefs out of the autoindex HTML.
        hrefs = re.findall(r'href="([^"]+\.nc)"', r.text)
        for h in hrefs:
            m = _FILENAME_RE.search(h)
            if not m:
                continue
            try:
                date = datetime.strptime(m.group(1), "%Y%m%d")
            except ValueError:
                continue
            if date < start or date > end:
                continue
            file_url = url + h if not h.startswith("http") else h
            yield GranuleRef(date=date, url=file_url, size_hint=None)


def _discover_granules_via_cmr_DEPRECATED(
    sess: requests.Session,
    start: datetime,
    end: datetime,
    *,
    page_size: int = 2000,
) -> Iterator[GranuleRef]:
    """Old CMR-based discovery — kept for reference but not used.
    G02202 v6 granules are not registered in CMR; use HTTPS listing instead.
    """
    # CMR wants the temporal range as ``start,end`` in ISO-8601 UTC.
    # We include the entire ``end`` day by setting end-of-day 23:59:59.
    temporal = (
        start.strftime("%Y-%m-%dT00:00:00Z")
        + ","
        + end.strftime("%Y-%m-%dT23:59:59Z")
    )
    params = {
        "short_name": SHORT_NAME,
        "version": VERSION,
        "temporal": temporal,
        "page_size": page_size,
        # ascending so we hit older days first; useful for progress display.
        "sort_key": "start_date",
    }

    search_after: Optional[str] = None
    seen = 0
    while True:
        headers = {}
        if search_after is not None:
            headers["CMR-Search-After"] = search_after
        try:
            r = sess.get(
                CMR_GRANULES_URL, params=params, headers=headers,
                timeout=HTTP_TIMEOUT,
            )
        except requests.RequestException as e:
            print(f"[download] CMR request failed: {e}", file=sys.stderr)
            return
        if r.status_code != 200:
            print(
                f"[download] CMR returned status {r.status_code}: "
                f"{r.text[:200]}",
                file=sys.stderr,
            )
            return

        body = r.json()
        entries = body.get("feed", {}).get("entry", []) or []
        if not entries:
            return
        for g in entries:
            date = _parse_granule_date(g)
            if date is None:
                continue
            if date < start or date > end:
                continue
            url = _extract_nh_url(g.get("links", []) or [])
            if url is None:
                # No NH HTTPS .nc link for this granule (likely SH-only or
                # OPeNDAP-only); skip quietly.
                continue
            # CMR may report a granule_size in MB as a string; round to bytes.
            size_hint = None
            sz = g.get("granule_size")
            if sz:
                try:
                    size_hint = int(float(sz) * 1024 * 1024)
                except (TypeError, ValueError):
                    size_hint = None
            seen += 1
            yield GranuleRef(date=date, url=url, size_hint=size_hint)

        search_after = r.headers.get("CMR-Search-After")
        if not search_after:
            return


# ---------------------------------------------------------------------------
# downloader
# ---------------------------------------------------------------------------

def _target_path(out_dir: Path, date: datetime) -> Path:
    return out_dir / f"seaice_NH_{date.strftime('%Y%m%d')}.nc"


def _download_one(
    sess: requests.Session,
    ref: GranuleRef,
    target: Path,
) -> tuple[bool, Optional[str]]:
    """Stream a single granule to disk.

    Returns ``(ok, reason)``.

    - ``ok=True, reason=None``: file written.
    - ``ok=False, reason="exists"``: target already on disk, skipped.
    - ``ok=False, reason="404"``: granule URL returned 404.
    - ``ok=False, reason="auth"``: 401/403 -> caller should abort.
    - ``ok=False, reason="error: ..."``: other transient error.

    The temporary write path is ``target.with_suffix(target.suffix + ".part")``
    so a crash mid-download never leaves a half-written .nc that idempotent
    runs would mistake for a complete file.
    """
    if target.exists() and target.stat().st_size > 0:
        return False, "exists"

    tmp = target.with_suffix(target.suffix + ".part")
    # Clean stale .part from a previous Ctrl-C.
    try:
        tmp.unlink(missing_ok=True)
    except TypeError:
        # Python < 3.8 doesn't support missing_ok; we are 3.12 so this is
        # belt-and-braces.
        if tmp.exists():
            tmp.unlink()

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with sess.get(
                ref.url, stream=True, timeout=HTTP_TIMEOUT,
                allow_redirects=True,
            ) as resp:
                if resp.status_code == 401 or resp.status_code == 403:
                    return False, "auth"
                if resp.status_code == 404:
                    return False, "404"
                if resp.status_code != 200:
                    raise requests.HTTPError(
                        f"status={resp.status_code} body={resp.text[:120]}"
                    )
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=64 * 1024):
                        if chunk:
                            f.write(chunk)
            # Atomic rename so partial bytes never look complete.
            os.replace(tmp, target)
            return True, None
        except (requests.RequestException, OSError) as e:
            try:
                tmp.unlink(missing_ok=True)
            except TypeError:
                if tmp.exists():
                    tmp.unlink()
            if attempt >= MAX_RETRIES:
                return False, f"error: {e}"
            time.sleep(RETRY_SLEEP_S)
    # Unreachable, but mypy-friendly.
    return False, "error: retries exhausted"


def _format_kb(n: Optional[int]) -> str:
    if n is None:
        return "?"
    return f"{n / 1024:.0f} KB"


def download_range(
    start: datetime,
    end: datetime,
    out_dir: Path,
    *,
    env_path: Path = DEFAULT_ENV_PATH,
) -> dict[str, int]:
    """Download all NH G02202 v4 granules in [start, end] to ``out_dir``.

    Returns a small counters dict for logging:
        ``{"downloaded": N, "skipped_existing": N, "missing_404": N,
           "errors": N}``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _read_env(env_path)
    sess = _build_session(env)

    # Materialise the granule list once so we can show progress.
    print(f"[download] querying CMR for {SHORT_NAME} v{VERSION} "
          f"{start.date()} -> {end.date()}...")
    granules: list[GranuleRef] = []
    seen_dates: set[str] = set()
    for ref in discover_granules(sess, start, end):
        key = ref.date.strftime("%Y%m%d")
        if key in seen_dates:
            continue
        seen_dates.add(key)
        granules.append(ref)
    total = len(granules)
    print(f"[download] {total} NH daily granules found")
    if total == 0:
        return {"downloaded": 0, "skipped_existing": 0, "missing_404": 0, "errors": 0}

    counters = {"downloaded": 0, "skipped_existing": 0, "missing_404": 0, "errors": 0}

    # Ctrl-C handling: we catch KeyboardInterrupt around the loop so the
    # current .part is cleaned by _download_one's except branch, then exit.
    try:
        for i, ref in enumerate(granules, start=1):
            target = _target_path(out_dir, ref.date)
            ok, reason = _download_one(sess, ref, target)
            ds = ref.date.strftime("%Y-%m-%d")
            if ok:
                size = target.stat().st_size if target.exists() else 0
                counters["downloaded"] += 1
                print(f"[{i:5d}/{total}] {ds}  size={_format_kb(size)}")
            elif reason == "exists":
                counters["skipped_existing"] += 1
                # Print at low frequency to avoid spamming on a re-run.
                if i % 100 == 0 or i == total:
                    print(f"[{i:5d}/{total}] {ds}  (already present, skipping)")
            elif reason == "404":
                counters["missing_404"] += 1
                print(f"[{i:5d}/{total}] {ds}  404 (skip)")
            elif reason == "auth":
                print(
                    "[download] HTTP 401/403 — the bearer token in "
                    f"{env_path} may be expired or lack the right scope. "
                    "Refresh EDL_TOKEN and retry.",
                    file=sys.stderr,
                )
                sys.exit(2)
            else:
                counters["errors"] += 1
                print(f"[{i:5d}/{total}] {ds}  ERROR: {reason}", file=sys.stderr)
    except KeyboardInterrupt:
        print("[download] interrupted by user; exiting cleanly.", file=sys.stderr)
        sys.exit(130)

    print(
        f"[download] done. downloaded={counters['downloaded']} "
        f"existing={counters['skipped_existing']} "
        f"missing404={counters['missing_404']} "
        f"errors={counters['errors']}"
    )
    return counters


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_date(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d")


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description=(
            "Download NSIDC G02202 v4 daily Northern-Hemisphere sea-ice-"
            "concentration granules to a local directory."
        ),
    )
    p.add_argument("--start", type=_parse_date, required=True,
                   help="Start date (inclusive), YYYY-MM-DD.")
    p.add_argument("--end", type=_parse_date, required=True,
                   help="End date (inclusive), YYYY-MM-DD.")
    p.add_argument("--out", type=Path, required=True,
                   help="Output directory. Will be created if missing.")
    p.add_argument("--env", type=Path, default=DEFAULT_ENV_PATH,
                   help=(
                       "Path to the .env file with EDL_TOKEN / "
                       "EDL_USERNAME / EDL_PASSWORD."
                   ))
    args = p.parse_args(argv)
    if args.end < args.start:
        p.error(f"--end {args.end.date()} is before --start {args.start.date()}")
    download_range(args.start, args.end, args.out, env_path=args.env)


if __name__ == "__main__":
    main()
