"""Errors safe to translate into actionable Telegram messages."""


class FeatureNotImplementedError(NotImplementedError):
    """Explicit scaffold boundary, never report it as successful work."""


class MissingRequiredDataError(ValueError):
    """A draft cannot proceed without a user decision."""


class StaleRevisionError(ValueError):
    """A callback or stage result targets an outdated item revision."""
