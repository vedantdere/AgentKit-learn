"""Terminal progress and incremental Claude SDK text rendering."""

import re
import sys
import threading
import time
from contextlib import contextmanager

_LOCK = threading.RLock()
_ACTIVE = []
_STREAMING = set()
_SPINNER_VISIBLE = False


def _clear_spinner():
    global _SPINNER_VISIBLE
    if _SPINNER_VISIBLE:
        print("\r\033[K", end="", file=sys.stderr, flush=True)
        _SPINNER_VISIBLE = False


def _safe_text(text):
    # Model text must not inject terminal escape/control sequences.
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(text))
    return "".join(c for c in text if c in "\n\t" or (ord(c) >= 32 and ord(c) != 127))


def log(message, *, enabled=True):
    if enabled:
        with _LOCK:
            _clear_spinner()
            if _STREAMING:
                print(file=sys.stderr)
                _STREAMING.clear()
            print(f"[aklearn] {message}", file=sys.stderr, flush=True)


@contextmanager
def stage(label, *, enabled=True):
    """Animate on terminals; keep redirected logs readable and stdout machine-readable."""
    start = time.monotonic()
    stop = threading.Event()
    animated = enabled and sys.stderr.isatty()
    log(label + " …", enabled=enabled)
    marker = object()
    if animated:
        with _LOCK:
            _ACTIVE.append(marker)

    def spin():
        global _SPINNER_VISIBLE
        frames = "|/-\\"
        index = 0
        while not stop.wait(0.15):
            with _LOCK:
                if not _ACTIVE or _ACTIVE[-1] is not marker or _STREAMING:
                    continue
                print(
                    f"\r[aklearn] {frames[index % 4]} {label} ({time.monotonic() - start:.0f}s)",
                    end="\033[K",
                    file=sys.stderr,
                    flush=True,
                )
                _SPINNER_VISIBLE = True
            index += 1

    worker = threading.Thread(target=spin, daemon=True) if animated else None
    if worker:
        worker.start()
    status = "done"
    try:
        yield
    except BaseException:
        status = "failed/cancelled"
        raise
    finally:
        stop.set()
        if worker:
            worker.join()
            with _LOCK:
                _ACTIVE.remove(marker)
                _clear_spinner()
        log(f"{label}: {status} ({time.monotonic() - start:.1f}s)", enabled=enabled)


class SDKRenderer:
    """One renderer per proposal: stream text and suppress completed-message echoes."""

    def __init__(self, *, verbose=True, callback=None):
        self.verbose = verbose
        self.callback = callback
        self.streamed = set()
        self.marker = object()

    def finish(self):
        with _LOCK:
            if self.marker in _STREAMING:
                print(file=sys.stderr, flush=True)
                _STREAMING.remove(self.marker)

    def text(self, text):
        if not self.verbose or not text:
            return
        with _LOCK:
            _clear_spinner()
            if self.marker not in _STREAMING:
                print("\nAssistant › ", end="", file=sys.stderr, flush=True)
                _STREAMING.add(self.marker)
            print(_safe_text(text), end="", file=sys.stderr, flush=True)

    def __call__(self, message):
        kind = type(message).__name__
        event = getattr(message, "event", None)
        if isinstance(event, dict):
            event_type = event.get("type")
            index = event.get("index", 0)
            if event_type == "message_start":
                self.finish()
                self.streamed.clear()
            elif event_type == "content_block_start":
                block = event.get("content_block", {})
                if block.get("type") == "text" and block.get("text"):
                    self.streamed.add(index)
                    self.text(block["text"])
                elif block.get("type") == "tool_use":
                    self.finish()
                    log(
                        "Calling tool: " + _safe_text(block.get("name", "tool")),
                        enabled=self.verbose,
                    )
            elif event_type == "content_block_delta":
                delta = event.get("delta", {})
                if delta.get("type") == "text_delta":
                    self.streamed.add(index)
                    self.text(delta.get("text", ""))
                # Do not display partial tool JSON, signatures or thinking payloads.
            elif event_type in {"content_block_stop", "message_stop"}:
                self.finish()
        elif kind == "AssistantMessage":
            # Some providers omit partial events. Render their completed text once.
            for index, block in enumerate(getattr(message, "content", [])):
                if type(block).__name__ == "TextBlock" and index not in self.streamed:
                    self.text(getattr(block, "text", ""))
            self.finish()
        elif kind == "ResultMessage":
            self.finish()
            log(
                f"Agent result: {getattr(message, 'subtype', 'unknown')}; "
                f"error={getattr(message, 'is_error', False)}; "
                f"turns={getattr(message, 'num_turns', 'unknown')}; "
                f"cost_usd={getattr(message, 'total_cost_usd', None)}",
                enabled=self.verbose,
            )
        elif kind == "SystemMessage":
            log(
                "Agent session: " + _safe_text(getattr(message, "subtype", "ready")),
                enabled=self.verbose,
            )
        if self.callback is not None:
            self.callback(message)
