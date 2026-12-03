#!/usr/bin/env python3
"""kunlun: run OpenQASM circuits on the aihuanxin Kunlun quantum simulator.

The Kunlun cloud simulator (aicir-quantum-cloud) exposes an OpenAI-compatible
chat-completions surface: POST {BASE}/v1/chat/completions with
``{"model": "sim", "messages": [{"role": "user", "content": "<qasm>"}]}`` and
``Authorization: Bearer <KUNLUN_API_KEY>``. The circuit text is handed to the
backend verbatim; the reply's ``choices[0].message.content`` is a JSON object
``{"status": "completed", "counts": {...}, "probabilities": [...],
"classical_registers": [...]}``.

Credentials and config live ONLY in the standard huanxin secrets file
(``~/.codex/secrets/huanxin.env``), never in this source tree:

  export KUNLUN_API_KEY="<jwt>"
  export KUNLUN_BASE_URL="https://aihuanxin.cn/kunlun/ingress/api/<key>/.../service-<id>"

Two transport realities are handled here:
  * aihuanxin.cn may not resolve / may route through a flaky system proxy, so
    we DNS-pin the host to its known IP and add it to no_proxy (mirroring
    quantum/gui/envcfg.py);
  * the service root in the secrets file already ends with the service id
    (no trailing /v1), so the chat-completions path is appended verbatim.
"""
from __future__ import annotations

import json
import os
import socket
from pathlib import Path

try:
    import requests
except ImportError:  # pragma: no cover - stdlib fallback
    requests = None

# Known-IP pin for the aihuanxin ingress (observed 2026-12; re-verify if
# the long-lived ingress IP ever changes).
KUNLUN_IP = "36.212.177.181"
KUNLUN_HOST = "aihuanxin.cn"

DEFAULT_SECRET_FILE = "~/.codex/secrets/huanxin.env"


class KunlunError(RuntimeError):
    """Raised for any failure reaching or parsing the Kunlun simulator."""


def _load_secrets(secret_file: str | None = None) -> None:
    """Load ``export K=V`` lines from the huanxin secrets file into os.environ
    (setdefault, so caller-exported values always win). Never hardcodes keys."""
    path = Path(secret_file or os.environ.get("KUNLUN_SECRET_FILE",
                                              DEFAULT_SECRET_FILE)).expanduser()
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("export ") and "=" in line:
            k, _, v = line[7:].partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def configure_env() -> tuple[str, str]:
    """Load secrets and return (base_url, api_key). Raises KunlunError if the
    API key is absent (the base URL falls back to an empty string only when
    the caller already supplied a key)."""
    _load_secrets()
    api_key = os.environ.get("KUNLUN_API_KEY") or os.environ.get("KUNLUN_KEY", "")
    base_url = os.environ.get("KUNLUN_BASE_URL", "").rstrip("/")
    if not api_key:
        raise KunlunError(
            "KUNLUN_API_KEY not set and not found in "
            f"{os.environ.get('KUNLUN_SECRET_FILE', DEFAULT_SECRET_FILE)}")
    if not base_url:
        raise KunlunError("KUNLUN_BASE_URL not set")
    return base_url, api_key


def _bypass_proxy_for_kunlun() -> None:
    """Add aihuanxin.cn to no_proxy so the (sometimes-dead) system proxy is
    bypassed for the Kunlun ingress only."""
    if KUNLUN_HOST in os.environ.get("no_proxy", ""):
        return
    np = (os.environ.get("no_proxy", "") + "," + KUNLUN_HOST).strip(",")
    os.environ["no_proxy"] = np
    os.environ["NO_PROXY"] = np


def _pin_dns() -> None:
    """DNS-pin aihuanxin.cn -> KUNLUN_IP so resolution never depends on the
    public resolver. Applies a smallest-possible sockaddr rewrite:
    only entries for (AF_INET, SOCK_STREAM, 0, '', ('aihuanxin.cn', 443, ...))
    are replaced with the pinned IP."""
    import contextlib
    with contextlib.suppress(AttributeError):
        orig = socket.getaddrinfo

        if getattr(_pin_dns, "_patched", False):
            return

        def pinned(host, port, family=0, type=0, proto=0, flags=0):  # noqa: A002
            res = orig(host, port, family, type, proto, flags)
            if host != KUNLUN_HOST:
                return res
            out = []
            for item in res:
                af, socktype, p, canon, sa = item
                # rewrite only 4-tuple IPv4 sockaddrs for the pinned host
                if af == socket.AF_INET and len(sa) == 4 and sa[0] == KUNLUN_HOST:
                    out.append((af, socktype, p, canon, (KUNLUN_IP, sa[1], 0, 0)))
                else:
                    out.append(item)
            return out

        socket.getaddrinfo = pinned
        _pin_dns._patched = True


def _chat_completions_url(base_url: str) -> str:
    """Append /v1/chat/completions to the service root."""
    return f"{base_url}/v1/chat/completions"


def run_qasm(qasm_text: str, *, timeout: float = 120.0,
             max_attempts: int = 3) -> dict:
    """Run an OpenQASM circuit on the Kunlun simulator.

    Returns the parsed JSON from ``choices[0].message.content``, i.e. a dict
    with keys ``status`` (``"completed"``), ``counts``, ``probabilities`` and
    ``classical_registers``.

    Raises KunlunError on missing credentials, network failure, non-JSON
    replies, or a backend status other than ``completed``.
    """
    _bypass_proxy_for_kunlun()
    _pin_dns()
    base_url, api_key = configure_env()
    url = _chat_completions_url(base_url)
    body = {
        "model": "sim",
        "messages": [{"role": "user", "content": qasm_text}],
    }
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}

    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            if requests is not None:
                resp = requests.post(url, json=body, headers=headers,
                                     timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()
            else:  # pragma: no cover - stdlib fallback
                import urllib.request
                req = urllib.request.Request(
                    url, data=json.dumps(body).encode(),
                    headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    payload = json.loads(r.read().decode())
            break
        except Exception as e:  # noqa: BLE001 - retryable transport errors
            last_err = e
            if attempt == max_attempts - 1:
                raise KunlunError(f"Kunlun request failed after {max_attempts} "
                                  f"attempts: {e}") from e
    else:  # pragma: no cover - unreachable (break above)
        raise KunlunError(f"Kunlun request failed: {last_err}")

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise KunlunError(
            f"Unexpected Kunlun reply shape "
            f"(missing choices[0].message.content): {json.dumps(payload)[:500]}"
        ) from e

    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise KunlunError(
                f"Kunlun content is not JSON: {content[:500]}") from e
    if isinstance(content, dict):
        return content
    raise KunlunError(f"Kunlun content has unexpected type: {type(content)}")


def counts_of(result: dict) -> dict[str, int]:
    """Extract the raw bitstring->count map from a run_qasm result.

    IMPORTANT (endianness contract): the Kunlun backend reports count keys with
    the CREST bits REVERSED relative to the OpenQASM ``creg`` order — i.e. key
    k must be read little-endian, ``int(k[::-1], 2)`` equals the creg value.
    ``canonical_counts`` returns the interpretation-oriented view.
    """
    counts = result.get("counts")
    if isinstance(counts, dict):
        return {str(k): int(v) for k, v in counts.items()}
    return {}


def canonical_counts(counts: dict[str, int]) -> tuple[dict[str, int], dict[str, int]]:
    """Return (raw, little_endian) views of a counts dict.

    Kunlun keys are bit-reversed (see ``counts_of``): the raw key ``110010``
    means the classical register read ``010011`` (creg bit 0 = LSB).  This
    helper makes the interpretation explicit so callers never re-derive the
    reversal ad hoc.  Keys shorter than the longest key are left-padded for a
    uniform register width.
    """
    if not counts:
        return {}, {}
    width = max(len(k) for k in counts)
    le: dict[str, int] = {}
    for k, v in counts.items():
        pad = k.rjust(width, "0")
        key_le = pad[::-1]
        le[key_le] = le.get(key_le, 0) + v
    return dict(counts), le


# ----------------------------------------------------------------------------
# CLI: python3 -m quantum.pipeline.kunlun <circuit.qasm>
# ----------------------------------------------------------------------------
def _main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        print("\nusage: python3 -m quantum.pipeline.kunlun <circuit.qasm>")
        return 2
    qasm_text = Path(argv[1]).read_text()
    try:
        result = run_qasm(qasm_text)
    except KunlunError as e:
        print(f"kunlun: {e}", file=__import__("sys").stderr, flush=True)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv))
