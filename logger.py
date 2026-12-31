"""Logging setup for the text-generation evaluation pipeline.

Provides 3 entry points:

- ``setup_logging(debug, log_dir)``: Called once at startup to attach a
    console handler and a rotating file handler to the root logger.
- ``update_log_file(log_dir)``: Called after the run output directory is known
    to redirect the rotating file handler alongside the run artifacts.
- ``get_logger(name)``: Returns a ``PipelineLogger`` instance that attaches
    pipeline context (task, model, method, seed) to every log record.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOG_FILENAME = "pipeline.log"
_LOG_FORMAT = "%(asctime)s [%(levelname)-5s] %(name)s%(context)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"
_CONTEXT_KEYS = ("task", "model", "method", "seed")

# Per-module level overrides applied in debug mode
_MODULE_LEVELS: dict[str, int] = {
    "run": logging.DEBUG,
    "evaluate": logging.DEBUG,
    "io_utils": logging.DEBUG,
    "decoders": logging.DEBUG,
    "metrics": logging.DEBUG,
    # Evita output eccessivo delle librerie esterne quando il root è a DEBUG
    "transformers": logging.WARNING,
    "huggingface_hub": logging.WARNING,
    "urllib3": logging.WARNING,
    "httpx": logging.WARNING,
    "torch": logging.WARNING,
}


class _ContextFilter(logging.Filter):
    """Build a formatted context tag on every LogRecord, defaulting to empty."""

    def filter(self, record: logging.LogRecord) -> bool:
        parts = [
            f"{key}={getattr(record, key)}"
            for key in _CONTEXT_KEYS
            if getattr(record, key, None) is not None
        ]
        record.context = f" [{' | '.join(parts)}]" if parts else ""
        return True


class PipelineLogger:
    """Wrapper for logging.Logger that attaches task/model/decoding context."""

    def __init__(self, name: str) -> None:
        self._log = logging.getLogger(name)
        self._context: dict[str, object] = {}

    def set_context(
        self,
        *,
        task: str | None = None,
        model: str | None = None,
        method: str | None = None,
        seed: int | None = None,
    ) -> None:
        """Replace the active context so stale fields never leak across stages."""
        raw = {"task": task, "model": model, "method": method, "seed": seed}
        self._context = {k: v for k, v in raw.items() if v is not None}

    def clear_context(self) -> None:
        """Clear all context fields."""
        self._context.clear()

    def _emit(self, level: int, msg: str, *args, **kw) -> None:
        if not self._log.isEnabledFor(level):
            return
        extra = {**self._context, **kw.pop("extra", {})}
        kw.setdefault("stacklevel", 3)
        self._log.log(level, msg, *args, extra=extra, **kw)

    def debug(self, msg: str, *args, **kw) -> None:
        self._emit(logging.DEBUG, msg, *args, **kw)

    def info(self, msg: str, *args, **kw) -> None:
        self._emit(logging.INFO, msg, *args, **kw)

    def warning(self, msg: str, *args, **kw) -> None:
        self._emit(logging.WARNING, msg, *args, **kw)

    def error(self, msg: str, *args, **kw) -> None:
        self._emit(logging.ERROR, msg, *args, **kw)

    def critical(self, msg: str, *args, **kw) -> None:
        self._emit(logging.CRITICAL, msg, *args, **kw)


def setup_logging(debug: bool = False, log_dir: Path | str | None = None) -> None:
    """Configure the root logger with console and rotating file handlers."""
    root = logging.getLogger()
    if root.handlers:
        return

    # Usa .parent.parent se logger.py si trova in una sottocartella (es. src/)
    resolved_log_dir = (
        Path(log_dir) if log_dir else Path(__file__).resolve().parent / "logs"
    )
    resolved_log_dir.mkdir(parents=True, exist_ok=True)

    root.setLevel(logging.DEBUG if debug else logging.INFO)

    formatter = logging.Formatter(_LOG_FORMAT, _DATE_FORMAT)
    ctx_filter = _ContextFilter()

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.addFilter(ctx_filter)
    root.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        filename=resolved_log_dir / _LOG_FILENAME,
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(ctx_filter)
    root.addHandler(file_handler)

    if debug:
        for module_name, module_level in _MODULE_LEVELS.items():
            logging.getLogger(module_name).setLevel(module_level)


def update_log_file(log_dir: Path | str) -> None:
    """Redirect the rotating file handler to log_dir/pipeline.log."""
    root = logging.getLogger()
    resolved = Path(log_dir)
    resolved.mkdir(parents=True, exist_ok=True)

    for handler in root.handlers[:]:
        if isinstance(handler, RotatingFileHandler):
            formatter = handler.formatter
            filters = list(handler.filters)
            root.removeHandler(handler)
            handler.close()

            new_handler = RotatingFileHandler(
                resolved / _LOG_FILENAME,
                maxBytes=5_000_000,
                backupCount=3,
                encoding="utf-8",
            )
            new_handler.setFormatter(formatter)
            for f in filters:
                new_handler.addFilter(f)
            root.addHandler(new_handler)
            return


def get_logger(name: str) -> PipelineLogger:
    """Return a PipelineLogger for the given dotted module name."""
    return PipelineLogger(name)