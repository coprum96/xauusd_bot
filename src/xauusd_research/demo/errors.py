"""Fail-closed errors for gold demo-run."""

from __future__ import annotations


class DemoError(RuntimeError):
    """Base error. Callers must not send, modify, or close after this."""


class PreflightError(DemoError):
    """Read-only preflight failed closed."""


class GuardError(DemoError):
    """Account, server, symbol, or ownership guard failed."""


class RiskConfigError(DemoError):
    """Gold risk config is missing, incomplete, or still a placeholder."""


class OwnershipError(DemoError):
    """Position ownership is ambiguous or does not belong to gold demo-run."""


class ClockError(DemoError):
    """Broker clock conversion is missing or ambiguous."""


class QuoteError(DemoError):
    """Quote is missing or stale."""


class LockError(DemoError):
    """Another gold demo-run instance holds the lock."""
