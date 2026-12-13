"""Typed exception hierarchy for fansub-agent."""

from __future__ import annotations


class FansubError(Exception):
    """Base error for all fansub-agent failures."""


class ConfigError(FansubError):
    """Invalid configuration, CLI flag enum, or missing credential."""


class ExternalToolError(FansubError):
    """Missing or failing external media/OCR/system binary."""


class RuntimeLostError(FansubError):
    """Recoverable remote Colab runtime, kernel, or proxy disconnect."""


class VerificationError(FansubError):
    """ASS verification gate failed."""
