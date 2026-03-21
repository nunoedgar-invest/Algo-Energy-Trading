"""
dee.utils.logging
=================
Structured logging configuration for the DEE pipeline.

Uses structlog for machine-readable JSON output in production and
pretty-printed coloured output in development.

Usage
-----
    from dee.utils.logging import configure_logging, get_logger

    configure_logging(level="INFO", json=True)   # call once at startup
    log = get_logger(__name__)
    log.info("NWP fetch complete", model="ecmwf", n_records=1440)

The `json=True` flag produces one JSON object per line, suitable for
ingestion by Datadog, Loki, or any log aggregator.

    {"event": "NWP fetch complete", "model": "ecmwf", "n_records": 1440,
     "level": "info", "timestamp": "2025-04-01T06:03:12.441Z", "logger": "dee.ingestion"}

In development (json=False), structlog produces coloured aligned output:
    2025-04-01 06:03:12 [info     ] NWP fetch complete   model=ecmwf n_records=1440
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def configure_logging(
    level: str = "INFO",
    json: bool = False,
    include_caller: bool = True,
) -> None:
    """
    Configure structlog and stdlib logging.

    Parameters
    ----------
    level          : Log level string — "DEBUG", "INFO", "WARNING", "ERROR"
    json           : True → JSON lines (production), False → pretty (dev)
    include_caller : Add module + function name to each log record
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    # Shared processors: always applied regardless of renderer
    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]

    if include_caller:
        shared_processors.append(structlog.processors.CallsiteParameterAdder(
            [structlog.processors.CallsiteParameter.FUNC_NAME,
             structlog.processors.CallsiteParameter.LINENO]
        ))

    if json:
        # Production: JSON lines
        renderer: Any = structlog.processors.JSONRenderer()
    else:
        # Development: coloured aligned console output
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=shared_processors + [
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processor=renderer,
        foreign_pre_chain=shared_processors,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(log_level)

    # Quieten noisy third-party loggers
    for noisy in ["urllib3", "botocore", "boto3", "s3transfer",
                  "cfgrib", "eccodes", "xarray"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a structlog logger bound to the given module name."""
    return structlog.get_logger(name)


# ---------------------------------------------------------------------------
# Context helpers — bind per-run metadata to all subsequent log calls
# ---------------------------------------------------------------------------

def bind_run_context(
    run_time: str = "",
    site_id: str = "",
    pipeline_step: str = "",
) -> None:
    """
    Bind shared context variables that will appear in every log record
    for the duration of the current thread/coroutine.

    Call at the start of each pipeline run:
        bind_run_context(run_time="2025-04-01T00:00:00Z", site_id="WF_CH_001")
    """
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        run_time=run_time,
        site_id=site_id,
        pipeline_step=pipeline_step,
    )


def clear_run_context() -> None:
    """Clear bound context variables (call at end of pipeline run)."""
    structlog.contextvars.clear_contextvars()
