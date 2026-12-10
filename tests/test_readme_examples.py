"""Run every ```python block in README.md so the examples cannot drift.

Each block is executed in a fresh namespace inside a temporary working
directory (some examples write ``traces.jsonl`` or ``./.duxxdb``).

* Hosted LLM calls are replaced by a canned provider, so the examples
  that build an ``Agent`` run offline and without API keys.
* Blocks that use the embedded DuxxDB backend are skipped unless the
  ``duxxdb`` extra is installed.
* Blocks that talk to a ``duxx-server`` daemon are skipped unless
  ``DUXX_SERVER_URL`` is set; their ``redis://localhost:6379`` URL is
  then pointed at that server (with ``protocol=2``, which every
  duxx-server release accepts).
"""

from __future__ import annotations

import gc
import os
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pytest

from duxx_ai.core import llm
from duxx_ai.core.llm import LLMResponse

README = Path(__file__).resolve().parents[1] / "README.md"
README_URL = "redis://localhost:6379"

_FENCE = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
_HEADING = re.compile(r"^#{2,3} (.+)$", re.M)


def _readme_blocks() -> list:
    text = README.read_text(encoding="utf-8")
    params = []
    for match in _FENCE.finditer(text):
        line = text.count("\n", 0, match.start()) + 2  # first line of code
        headings = _HEADING.findall(text, 0, match.start())
        slug = re.sub(r"[^a-z0-9]+", "-", headings[-1].lower()).strip("-") if headings else "top"
        params.append(pytest.param(match.group(1), line, id=f"L{line}-{slug}"))
    return params


def _server_url() -> str | None:
    url = os.environ.get("DUXX_SERVER_URL")
    if not url:
        return None
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query))
    query.setdefault("protocol", "2")
    return urlunsplit(parts._replace(query=urlencode(query)))


@pytest.fixture
def canned_llm(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace every provider's ``complete`` with an offline canned reply."""
    calls: list[str] = []

    async def complete(self, conversation, tools=None, system_prompt=""):
        calls.append(f"{self.config.provider}:{self.config.model}")
        return LLMResponse(
            content="4",
            model=self.config.model,
            usage={"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        )

    for provider_cls in set(llm.PROVIDERS.values()):
        monkeypatch.setattr(provider_cls, "complete", complete)
    return calls


def test_readme_has_python_examples() -> None:
    assert len(_readme_blocks()) >= 10


@pytest.mark.parametrize(("code", "line"), _readme_blocks())
def test_readme_example_runs(
    code: str,
    line: int,
    canned_llm: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if "DuxxBackend(" in code:
        pytest.importorskip("duxxdb")
    if README_URL in code:
        pytest.importorskip("redis")
        url = _server_url()
        if url is None:
            pytest.skip("needs a duxx-server; set DUXX_SERVER_URL to run")
        code = code.replace(README_URL, url)

    monkeypatch.chdir(tmp_path)
    namespace: dict = {"__name__": "__readme__"}
    try:
        exec(compile(code, f"README.md:{line}", "exec"), namespace)
    finally:
        # Drop the example's objects while still in tmp_path: an embedded
        # DuxxDB store opened at a relative path flushes there on close.
        namespace.clear()
        gc.collect()
