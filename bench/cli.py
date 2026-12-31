"""Drive Procedura-supported coding-plan CLIs (`codex`, `claude`) headlessly.

Every method runs through one of the authenticated CLIs (`codex` or `claude`);
no separate model API key is assumed. This module mirrors 3DHarnessBench's
isolation, process-group reaping, stream-json/transcript usage recovery, and
cross-CLI token normalization:

- Process-group ownership (`start_new_session=True` + `os.killpg`) so timeouts
  cleanly reap grandchild processes instead of leaking background tools.
- Memory and project-config isolation (`isolate=True` by default for non-
  Procedura methods; `isolate=False` still disables cross-session auto-memory
  while allowing Procedura's workspace-local MCP/hooks/skills to load).
- Stdin prompt delivery (`-` for Codex, piped stdin for Claude) so long prompts
  never hit argv limits or break flag parsing.
- Claude `--output-format stream-json --verbose --session-id <uuid>` plus
  transcript recovery so even timed-out runs retain full token & API call counts.
- Codex task-local `CODEX_HOME` (symlinking `auth.json` and `config.toml` from
  the active login so custom providers work without copying secrets) plus
  rollout `token_count` recovery and summed `turn.completed` accounting.
- Harmonized token definitions matching 3DHarnessBench `usage_accounting.py`:
  * `input` includes cached prompt tokens for both Claude and Codex.
  * `total` = `input + cache_write + output` (never double-counting cached).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .common import SUPPORTED_CLIS, which, write_json

TOKEN_KEYS = ("input", "input_cached", "cache_write", "output",
              "reasoning", "total")

CODEX_NO_MEMORY_FLAGS = (
    "-c", "features.memories=false",
    "-c", "memories.generate_memories=false",
    "-c", "memories.use_memories=false",
)
CODEX_ISOLATE_FLAGS = (
    "-c", "project_doc_max_bytes=0",
    "-c", "features.hooks=false",
)

LIMIT_INDICATORS = (
    "rate limit",
    "rate_limit",
    "usage limit",
    "quota",
    "429",
    "530",
    "cloudflare",
    "too many requests",
    "overloaded",
    "credit balance",
    "billing",
)


class BackendLimitError(RuntimeError):
    """Raised when a coding-plan CLI hits a provider/account usage limit."""

    def __init__(self, message: str, *, usage: dict | None = None):
        super().__init__(message)
        self.usage = usage


@dataclass
class CliRun:
    cli: str
    command: list[str]
    cwd: Path
    returncode: int | None
    timed_out: bool
    elapsed_s: float
    stdout: str
    stderr: str
    final_text: str = ""
    errors: list[str] = field(default_factory=list)
    session_id: str | None = None
    usage: dict = field(default_factory=dict)
    limit_error: bool = False


def _num(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _tokens(*, input_total=None, input_cached=None, cache_write=None,
            output=None, reasoning=None, total=None) -> dict:
    if total is None:
        parts = (input_total, cache_write, output)
        total = (sum(v for v in parts if v is not None)
                 if any(v is not None for v in parts) else None)
    return {
        "input": input_total,
        "input_cached": input_cached,
        "cache_write": cache_write,
        "output": output,
        "reasoning": reasoning,
        "total": total,
    }


def empty_usage(cli: str) -> dict:
    return {
        "schema": 1,
        "cli": cli,
        "tokens": {k: None for k in TOKEN_KEYS},
        "cost_usd": None,
        "agent_seconds": 0.0,
        "attempt_count": 0,
        "api_calls": None,
        "session_id": None,
    }


def merge_usage(total: dict, usage: dict) -> None:
    """Accumulate one CLI run's usage into an instance-level usage dict."""
    if not usage:
        return
    total["attempt_count"] = (total.get("attempt_count") or 0) + (
        usage.get("attempt_count") or 1
    )
    elapsed = _num(usage.get("agent_seconds"))
    if elapsed is not None:
        total["agent_seconds"] = round(
            float(total.get("agent_seconds") or 0.0) + float(elapsed), 3
        )
    api_calls = _num(usage.get("api_calls"))
    if api_calls is not None:
        total["api_calls"] = int((total.get("api_calls") or 0) + api_calls)
    cost = _num(usage.get("cost_usd"))
    if cost is not None:
        total["cost_usd"] = round(
            float(total.get("cost_usd") or 0.0) + float(cost), 6
        )
    tokens = total.setdefault("tokens", {k: None for k in TOKEN_KEYS})
    for key in TOKEN_KEYS:
        val = _num((usage.get("tokens") or {}).get(key))
        if val is not None:
            tokens[key] = (tokens.get(key) or 0) + val
    if usage.get("session_id"):
        total["session_id"] = usage["session_id"]


def is_limit_error(text: str) -> bool:
    """Detect quota / rate-limit errors that should halt batch execution."""
    lower = (text or "").lower()
    return any(indicator in lower for indicator in LIMIT_INDICATORS)


def _json_lines(text: str):
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            yield obj


def _accumulate(dst: dict, src: dict) -> None:
    for key, value in src.items():
        num = _num(value)
        if num is not None:
            dst[key] = dst.get(key, 0) + num


def _claude_config_dir() -> Path:
    return Path(
        os.environ.get("CLAUDE_CONFIG_DIR", str(Path.home() / ".claude"))
    ).expanduser().resolve()


def _claude_project_dir(cwd: Path) -> Path:
    slug = re.sub(r"[^A-Za-z0-9]", "-", str(cwd.resolve()))
    return _claude_config_dir() / "projects" / slug


def _find_claude_transcripts(session_id: str | None, cwd: Path) -> list[Path]:
    if not session_id:
        return []
    found: list[Path] = []
    direct = _claude_project_dir(cwd) / f"{session_id}.jsonl"
    if direct.is_file() and direct.stat().st_size > 0:
        found.append(direct)
    else:
        projects_root = _claude_config_dir() / "projects"
        if projects_root.is_dir():
            for path in sorted(projects_root.rglob(f"{session_id}*.jsonl")):
                if path.is_file() and path.stat().st_size > 0:
                    found.append(path)
    return found


def parse_claude_transcripts(paths: list[Path]) -> tuple[dict, int]:
    """Aggregate per-requestId usage from Claude JSONL transcripts.

    Mirrors 3DHarnessBench `ClaudeAgent.collect_usage`: each streaming
    `assistant` event for a given `requestId` carries usage as-of that chunk,
    so the entry with the highest `output_tokens` is that request's final total.
    Synthetic local notices (`model == "<synthetic>"`) are skipped.
    """
    per_request: dict[tuple[str, str], dict] = {}
    for path in paths:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for event in _json_lines(text):
            if event.get("type") != "assistant":
                continue
            message = event.get("message") or {}
            if not isinstance(message, dict):
                continue
            if str(message.get("model") or "") == "<synthetic>":
                continue
            usage = message.get("usage") or {}
            if not isinstance(usage, dict) or not usage:
                continue
            req_id = event.get("requestId") or message.get("id")
            if not req_id:
                continue
            key = (path.name, str(req_id))
            prev = per_request.get(key)
            if prev is None or (_num(usage.get("output_tokens")) or 0) >= (
                _num(prev.get("output_tokens")) or 0
            ):
                per_request[key] = usage
    totals: dict = {}
    for usage in per_request.values():
        _accumulate(totals, usage)
    return totals, len(per_request)


def parse_claude_stream(stdout: str) -> dict:
    """Parse Claude `--output-format stream-json --verbose` stdout (or single JSON)."""
    session_id = None
    final_text = ""
    last_assistant_text = ""
    result_event: dict = {}
    errors: list[str] = []
    per_request: dict[str, dict] = {}
    for event in _json_lines(stdout):
        if event.get("session_id"):
            session_id = str(event["session_id"])
        etype = event.get("type")
        if etype == "assistant":
            message = event.get("message") or {}
            if isinstance(message, dict):
                for block in message.get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text = block.get("text")
                        if isinstance(text, str) and text:
                            last_assistant_text = text
                if str(message.get("model") or "") != "<synthetic>":
                    usage = message.get("usage") or {}
                    req_id = event.get("requestId") or message.get("id")
                    if isinstance(usage, dict) and usage and req_id:
                        key = str(req_id)
                        prev = per_request.get(key)
                        if prev is None or (_num(usage.get("output_tokens")) or 0) >= (
                            _num(prev.get("output_tokens")) or 0
                        ):
                            per_request[key] = usage
        elif etype == "result":
            result_event = event
            if isinstance(event.get("result"), str) and event["result"]:
                final_text = event["result"]
            if event.get("is_error"):
                err_msg = event.get("result") or event.get("error") or json.dumps(event)
                errors.append(str(err_msg))
        elif etype == "error":
            errors.append(str(event.get("error") or event.get("message") or json.dumps(event)))
        elif etype is None and ("usage" in event or "total_cost_usd" in event):
            # Legacy single-JSON fallback (e.g. unit tests)
            result_event = event
            if isinstance(event.get("result"), str):
                final_text = event["result"]

    stream_usage: dict = {}
    for usage in per_request.values():
        _accumulate(stream_usage, usage)
    return {
        "session_id": session_id or result_event.get("session_id"),
        "final_text": final_text or last_assistant_text,
        "result_event": result_event,
        "stream_usage": stream_usage,
        "stream_requests": len(per_request),
        "errors": errors,
    }


def parse_codex_rollouts(paths: list[Path]) -> tuple[dict, int]:
    """Read Codex rollout JSONL `token_count` records (mirrors `CodexAgent`)."""
    totals: dict = {}
    requests = 0
    for path in paths:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        running: dict = {}
        for event in _json_lines(text):
            payload = event.get("payload") or {}
            if not isinstance(payload, dict) or payload.get("type") != "token_count":
                continue
            info = payload.get("info") or {}
            if not isinstance(info, dict):
                continue
            last = info.get("last_token_usage") or {}
            if not last:
                continue
            requests += 1
            running = info.get("total_token_usage") or running
        _accumulate(totals, running)
    return totals, requests


def parse_codex_stream(stdout: str) -> dict:
    """Parse `codex exec --json` stdout, summing all `turn.completed` events."""
    thread_id = None
    final_text = ""
    usage: dict = {}
    turns = 0
    errors: list[str] = []
    for event in _json_lines(stdout):
        kind = event.get("type")
        if kind in ("thread.started", "thread_started"):
            thread_id = event.get("thread_id") or event.get("id") or thread_id
        elif kind == "item.completed":
            item = event.get("item") or {}
            if isinstance(item, dict) and item.get("type") == "agent_message":
                text = item.get("text")
                if isinstance(text, str) and text:
                    final_text = text
        elif kind in ("turn.completed", "turn_completed"):
            turns += 1
            turn_usage = event.get("usage") or {}
            if isinstance(turn_usage, dict):
                _accumulate(usage, turn_usage)
        elif kind in ("error", "turn.failed"):
            msg = event.get("message") or (
                (event.get("error") or {}).get("message")
                if isinstance(event.get("error"), dict) else None
            ) or json.dumps(event)
            errors.append(str(msg))
    return {
        "thread_id": thread_id,
        "final_text": final_text,
        "usage": usage,
        "turns": turns,
        "errors": errors,
    }


def normalize_usage(cli: str, raw: dict, elapsed_s: float) -> dict:
    """Translate a CLI's native accounting into the harmonized usage.json schema.

    Matches 3DHarnessBench `core/harness/usage_accounting.py`:
    - Claude `input` = `input_tokens + cache_read_input_tokens`.
    - Codex `input_tokens` already includes `cached_input_tokens`, and
      `output_tokens` already includes `reasoning_output_tokens`.
    - `total` = `input + cache_write + output` (no cached double-counting).
    """
    if cli not in SUPPORTED_CLIS:
        raise ValueError(f"Unsupported coding-plan CLI: {cli} (supported: {', '.join(SUPPORTED_CLIS)})")

    tokens = _tokens()
    cost = None
    api_calls = None
    session_id = raw.get("session_id") or raw.get("thread_id")

    if cli == "claude":
        models = raw.get("modelUsage") or {}
        usage = raw.get("usage") or {}
        if isinstance(raw.get("transcript_usage"), dict) and raw["transcript_usage"]:
            tu = raw["transcript_usage"]
            uncached = _num(tu.get("input_tokens"))
            cached = _num(tu.get("cache_read_input_tokens"))
            tokens = _tokens(
                input_total=((uncached or 0) + (cached or 0))
                if (uncached is not None or cached is not None) else None,
                input_cached=cached,
                cache_write=_num(tu.get("cache_creation_input_tokens")),
                output=_num(tu.get("output_tokens")),
            )
            api_calls = _num(raw.get("api_calls"))
        elif isinstance(models, dict) and models:
            totals = {k: 0 for k in ("input", "input_cached", "cache_write", "output")}
            present = {k: False for k in totals}
            for item in models.values():
                if not isinstance(item, dict):
                    continue
                inc = _num(item.get("inputTokens"))
                crd = _num(item.get("cacheReadInputTokens"))
                cwr = _num(item.get("cacheCreationInputTokens"))
                out = _num(item.get("outputTokens"))
                vals = {
                    "input": ((inc or 0) + (crd or 0))
                    if (inc is not None or crd is not None) else None,
                    "input_cached": crd,
                    "cache_write": cwr,
                    "output": out,
                }
                for key, val in vals.items():
                    if val is not None:
                        totals[key] += val
                        present[key] = True
            tokens = _tokens(
                input_total=totals["input"] if present["input"] else None,
                input_cached=totals["input_cached"] if present["input_cached"] else None,
                cache_write=totals["cache_write"] if present["cache_write"] else None,
                output=totals["output"] if present["output"] else None,
            )
            api_calls = _num(raw.get("api_calls")) or _num(raw.get("num_turns"))
        elif isinstance(usage, dict) and usage:
            uncached = _num(usage.get("input_tokens"))
            cached = _num(usage.get("cache_read_input_tokens"))
            tokens = _tokens(
                input_total=((uncached or 0) + (cached or 0))
                if (uncached is not None or cached is not None) else None,
                input_cached=cached,
                cache_write=_num(usage.get("cache_creation_input_tokens")),
                output=_num(usage.get("output_tokens")),
            )
            api_calls = _num(raw.get("api_calls")) or _num(raw.get("num_turns"))
        cost = _num(raw.get("total_cost_usd"))
    elif cli == "codex":
        usage = raw.get("rollout_usage") or raw.get("usage") or {}
        if isinstance(usage, dict) and usage:
            inp = _num(usage.get("input_tokens"))
            if inp is None:
                inp = _num(usage.get("prompt_tokens"))
            cached = _num(usage.get("cached_input_tokens"))
            if cached is None:
                cached = _num(usage.get("cached_tokens"))
            cwr = _num(usage.get("cache_write_input_tokens"))
            out = _num(usage.get("output_tokens"))
            if out is None:
                out = _num(usage.get("completion_tokens"))
            reas = _num(usage.get("reasoning_output_tokens"))
            if reas is None:
                reas = _num(usage.get("reasoning_tokens"))
            total_tok = _num(usage.get("total_tokens"))
            tokens = _tokens(
                input_total=inp,
                input_cached=cached,
                cache_write=cwr,
                output=out,
                reasoning=reas,
                total=total_tok,
            )
        api_calls = _num(raw.get("api_calls")) or _num(raw.get("turns"))

    return {
        "schema": 1,
        "cli": cli,
        "tokens": tokens,
        "cost_usd": cost,
        "agent_seconds": round(float(elapsed_s), 3),
        "attempt_count": 1,
        "api_calls": int(api_calls) if api_calls is not None else None,
        "session_id": session_id,
    }


def parse_cli_output(cli: str, stdout: str) -> tuple[str | None, dict]:
    """Return (session_id, parsed native payload) from a CLI stdout capture."""
    if cli == "claude":
        parsed = parse_claude_stream(stdout)
        result = dict(parsed["result_event"])
        if parsed["stream_usage"]:
            result["transcript_usage"] = parsed["stream_usage"]
            result["api_calls"] = parsed["stream_requests"]
        if parsed["session_id"]:
            result["session_id"] = parsed["session_id"]
        result["_final_text"] = parsed["final_text"]
        result["_errors"] = parsed["errors"]
        return parsed["session_id"], result
    if cli == "codex":
        parsed = parse_codex_stream(stdout)
        return parsed["thread_id"], {
            "thread_id": parsed["thread_id"],
            "usage": parsed["usage"],
            "turns": parsed["turns"] or None,
            "_final_text": parsed["final_text"],
            "_errors": parsed["errors"],
        }
    raise ValueError(f"Unsupported coding-plan CLI: {cli} (supported: {', '.join(SUPPORTED_CLIS)})")


def _active_codex_home() -> Path:
    return Path(
        os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))
    ).expanduser().resolve()


def prepare_codex_home(state_dir: Path) -> Path:
    """Create a task-local CODEX_HOME isolating sessions and memory stores.

    Symlinks `auth.json` and `config.toml` from the active Codex login (never
    copying credentials onto disk in benchmark outputs) so custom coding-plan
    providers continue working while `sessions/` and `memories_*.sqlite` stay
    strictly isolated per case.
    """
    active = _active_codex_home()
    home = (state_dir / "codex_home").resolve()
    home.mkdir(parents=True, exist_ok=True)
    if active != home:
        for filename in ("auth.json", "config.toml"):
            source = active / filename
            target = home / filename
            if target.is_symlink() or target.exists():
                target.unlink()
            if source.is_file():
                target.symlink_to(source)
    return home


def prepare_claude_settings(state_dir: Path, *, exclude_project_md: bool) -> tuple[Path, Path | None, dict[str, str]]:
    """Write run-local Claude settings turning cross-session memory off."""
    state_dir = state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    settings: dict = {
        "autoMemoryEnabled": False,
        "autoDreamEnabled": False,
        "autoMemoryDirectory": str(state_dir / "claude_memory"),
    }
    if exclude_project_md:
        settings["claudeMdExcludes"] = [
            "**/CLAUDE.md",
            "**/CLAUDE.local.md",
            "**/AGENTS.md",
        ]
    settings_path = state_dir / (
        "claude-no-memory-isolated.settings.json"
        if exclude_project_md else "claude-no-memory.settings.json"
    )
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    empty_mcp = None
    if exclude_project_md:
        empty_mcp = state_dir / "empty-mcp.json"
        empty_mcp.write_text(json.dumps({"mcpServers": {}}, indent=2) + "\n")
    env = {
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_ORG_MEMORY": "1",
    }
    return settings_path, empty_mcp, env


def build_command(
    cli: str,
    prompt_file: Path | None = None,
    *,
    cwd: Path | None = None,
    resume: str | None = None,
    session_id: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    isolate: bool = True,
    settings_path: Path | None = None,
    mcp_config: Path | None = None,
    tools: list[str] | tuple[str, ...] | None = None,
    sandbox: str | None = None,
    images: list[Path] | tuple[Path, ...] | None = None,
    trust_cwd: bool = False,
    bypass_hook_trust: bool = False,
    cli_args: list[str] | None = None,
) -> list[str]:
    """Build a headless non-interactive CLI invocation (prompt delivered via stdin)."""
    if cli not in SUPPORTED_CLIS:
        raise ValueError(f"Unsupported coding-plan CLI: {cli} (supported: {', '.join(SUPPORTED_CLIS)})")
    extra = list(cli_args or [])

    if cli == "claude":
        command = [
            "claude", "-p",
            "--output-format", "stream-json",
            "--verbose",
            "--permission-mode", "bypassPermissions",
        ]
        if resume:
            command += ["--resume", resume]
        elif session_id:
            command += ["--session-id", session_id]
        if model:
            command += ["--model", model]
        if effort:
            command += ["--effort", effort]
        if settings_path:
            command += ["--settings", str(settings_path)]
        if isolate:
            command += ["--setting-sources", "user"]
        if mcp_config:
            command += ["--mcp-config", str(mcp_config), "--strict-mcp-config"]
        if tools is not None:
            command += ["--tools", ",".join(tools)]
        command.extend(extra)
        return command

    # codex
    if resume:
        command = ["codex", "exec", "resume", "--json", "--skip-git-repo-check"]
    else:
        command = ["codex", "exec", "--json", "--skip-git-repo-check"]
        if cwd is not None:
            command += ["-C", str(cwd)]
    if sandbox and not resume:
        command += ["--sandbox", sandbox]
    else:
        command.append("--dangerously-bypass-approvals-and-sandbox")
    if bypass_hook_trust and not resume:
        command.append("--dangerously-bypass-hook-trust")
    if model:
        command += ["-m", model]
    if effort:
        command += ["-c", f'model_reasoning_effort="{effort}"']
    command.extend(CODEX_NO_MEMORY_FLAGS)
    if isolate:
        command.extend(CODEX_ISOLATE_FLAGS)
    if trust_cwd and cwd is not None:
        command += ["-c", f"projects.{json.dumps(str(cwd.resolve()))}.trust_level=\"trusted\""]
    for img in images or ():
        command += ["-i", str(img)]
    command.extend(extra)
    if resume:
        command.append(resume)
    command.append("-")
    return command


def _stop_process_group(proc: subprocess.Popen, grace: float = 5.0) -> None:
    """Terminate a CLI process and its entire child process group."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _find_codex_rollouts(codex_home: Path, thread_id: str | None) -> list[Path]:
    sessions_dir = codex_home / "sessions"
    if not sessions_dir.is_dir():
        return []
    if thread_id:
        hits = [
            p for p in sorted(sessions_dir.rglob(f"*{thread_id}*.jsonl"))
            if p.is_file() and p.stat().st_size > 0
        ]
        if hits:
            return hits
    return []


def wrap_command_with_mount_mask(
    command: list[str],
    mask_paths: list[Path] | tuple[Path, ...],
) -> list[str]:
    """Run `command` inside an unprivileged Linux mount namespace masking paths.

    Each existing directory in `mask_paths` is overlaid with an empty read-only
    tmpfs inside the child mount namespace so an agent with shell access cannot
    inspect ground-truth datasets or sibling benchmark outputs on the host.
    """
    existing: list[str] = []
    seen: set[str] = set()
    for raw in mask_paths:
        resolved = Path(raw).expanduser().resolve()
        s = str(resolved)
        if s not in seen and resolved.is_dir():
            seen.add(s)
            existing.append(s)
    if not existing:
        return list(command)
    unshare_bin = shutil.which("unshare")
    if not unshare_bin:
        raise RuntimeError(
            "Mount-namespace isolation requested (mask_paths) but `unshare` "
            "was not found on PATH."
        )
    helper = (
        "set -e\n"
        "mount --make-rslave / 2>/dev/null || true\n"
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--" ]; then shift; break; fi\n'
        '  if [ -d "$1" ]; then\n'
        '    mount -t tmpfs -o size=1M,ro tmpfs "$1"\n'
        "  fi\n"
        "  shift\n"
        "done\n"
        'exec "$@"\n'
    )
    return [unshare_bin, "-rm", "/bin/bash", "-c", helper, "bench_mount_mask", *existing, "--", *command]


def run_cli(
    cli: str,
    prompt_file: Path,
    cwd: Path,
    *,
    timeout: int,
    resume: str | None = None,
    log_dir: Path | None = None,
    state_dir: Path | None = None,
    model: str | None = None,
    effort: str | None = None,
    isolate: bool = True,
    mcp_config: Path | None = None,
    tools: list[str] | tuple[str, ...] | None = None,
    sandbox: str | None = None,
    images: list[Path] | tuple[Path, ...] | None = None,
    trust_cwd: bool = False,
    bypass_hook_trust: bool = False,
    cli_args: list[str] | None = None,
    env_extra: dict[str, str] | None = None,
    mask_paths: list[Path] | tuple[Path, ...] | None = None,
) -> CliRun:
    """Execute one headless CLI turn with process-group reaping and full accounting."""
    if cli not in SUPPORTED_CLIS:
        raise ValueError(f"Unsupported coding-plan CLI: {cli} (supported: {', '.join(SUPPORTED_CLIS)})")
    executable = which([cli, str(Path.home() / ".local/bin" / cli)])
    if not executable:
        raise RuntimeError(f"Coding-plan CLI not found: {cli}")

    prompt_text = Path(prompt_file).read_text(encoding="utf-8")
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)

    temp_state_dir: tempfile.TemporaryDirectory | None = None
    if state_dir is None:
        if log_dir is not None:
            resolved_state = (log_dir / "_state").resolve()
        else:
            temp_state_dir = tempfile.TemporaryDirectory(prefix="bench_cli_state_")
            resolved_state = Path(temp_state_dir.name)
    else:
        resolved_state = state_dir.resolve()
    resolved_state.mkdir(parents=True, exist_ok=True)

    session_id = resume
    settings_path = None
    effective_mcp = mcp_config
    codex_home = None

    try:
        if cli == "claude":
            if not session_id:
                session_id = str(uuid.uuid4())
            settings_path, empty_mcp, claude_env = prepare_claude_settings(
                resolved_state, exclude_project_md=isolate
            )
            env.update(claude_env)
            if isolate and effective_mcp is None:
                effective_mcp = empty_mcp
        elif cli == "codex":
            codex_home = prepare_codex_home(resolved_state)
            env["CODEX_HOME"] = str(codex_home)

        command = build_command(
            cli,
            cwd=cwd,
            resume=resume,
            session_id=session_id,
            model=model,
            effort=effort,
            isolate=isolate,
            settings_path=settings_path,
            mcp_config=effective_mcp,
            tools=tools,
            sandbox=sandbox,
            images=images,
            trust_cwd=trust_cwd,
            bypass_hook_trust=bypass_hook_trust,
            cli_args=cli_args,
        )
        command[0] = executable
        exec_command = (
            wrap_command_with_mount_mask(command, mask_paths)
            if mask_paths else command
        )

        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + f"_{uuid.uuid4().hex[:6]}"
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            stdout_path = log_dir / f"{cli}_{stamp}.stdout"
            stderr_path = log_dir / f"{cli}_{stamp}.stderr"
        else:
            stdout_path = resolved_state / f"{cli}_{stamp}.stdout"
            stderr_path = resolved_state / f"{cli}_{stamp}.stderr"

        started = time.monotonic()
        timed_out = False
        returncode: int | None = None
        with stdout_path.open("w", encoding="utf-8") as out_f, \
                stderr_path.open("w", encoding="utf-8") as err_f:
            proc = subprocess.Popen(
                exec_command,
                cwd=str(cwd),
                env=env,
                stdin=subprocess.PIPE,
                stdout=out_f,
                stderr=err_f,
                text=True,
                start_new_session=True,
            )
            try:
                proc.communicate(input=prompt_text, timeout=timeout)
                returncode = proc.returncode
                _stop_process_group(proc, grace=1.0)
            except subprocess.TimeoutExpired:
                timed_out = True
                returncode = 124
                _stop_process_group(proc, grace=5.0)
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            except BaseException:
                _stop_process_group(proc, grace=2.0)
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
        elapsed = time.monotonic() - started

        stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")

        parsed_sid, raw = parse_cli_output(cli, stdout)
        effective_sid = parsed_sid or session_id
        final_text = str(raw.pop("_final_text", "") or "")
        errors = list(raw.pop("_errors", []) or [])

        # Recover usage from native transcripts / rollouts (crucial on timeout).
        if cli == "claude" and effective_sid:
            transcripts = _find_claude_transcripts(effective_sid, cwd)
            if transcripts:
                if log_dir is not None:
                    for src in transcripts:
                        dst = log_dir / f"claude_transcript_{src.name}"
                        try:
                            shutil.copy2(src, dst)
                        except OSError:
                            pass
                tu, reqs = parse_claude_transcripts(transcripts)
                if reqs > 0:
                    raw["transcript_usage"] = tu
                    raw["api_calls"] = reqs
            raw["session_id"] = effective_sid
        elif cli == "codex" and codex_home is not None and effective_sid:
            rollouts = _find_codex_rollouts(codex_home, effective_sid)
            if rollouts:
                if log_dir is not None:
                    for src in rollouts:
                        dst = log_dir / f"codex_rollout_{src.name}"
                        try:
                            shutil.copy2(src, dst)
                        except OSError:
                            pass
                ru, reqs = parse_codex_rollouts(rollouts)
                if reqs > 0:
                    raw["rollout_usage"] = ru
                    raw["api_calls"] = reqs
            raw["thread_id"] = effective_sid

        usage = normalize_usage(cli, raw, elapsed)
        if effective_sid:
            usage["session_id"] = effective_sid

        limit_evidence = "\n".join(errors + ([stderr] if returncode not in (0, None) else []))
        hit_limit = is_limit_error(limit_evidence) or (
            bool(final_text) and not timed_out and returncode not in (0, None) and is_limit_error(final_text)
        )

        if log_dir is not None:
            write_json(log_dir / f"{cli}_{stamp}.command.json", {
                "command": command,
                "cwd": str(cwd),
                "returncode": returncode,
                "timed_out": timed_out,
                "elapsed_s": round(elapsed, 3),
                "session_id": effective_sid,
                "usage": usage,
                "errors": errors,
                "limit_error": hit_limit,
            })

        return CliRun(
            cli=cli,
            command=command,
            cwd=cwd,
            returncode=returncode,
            timed_out=timed_out,
            elapsed_s=elapsed,
            stdout=stdout,
            stderr=stderr,
            final_text=final_text,
            errors=errors,
            session_id=effective_sid,
            usage=usage,
            limit_error=hit_limit,
        )
    finally:
        if temp_state_dir is not None:
            temp_state_dir.cleanup()
