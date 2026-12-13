"""Stable operational codes. Never expose raw exception messages to a chat or log."""

import errno
import sqlite3


class AppError(Exception):
    code = "stage_failed"


class FeatureNotImplementedError(AppError, NotImplementedError):
    code = "not_implemented"


class MissingRequiredDataError(AppError, ValueError):
    code = "missing_required_data"


class StaleRevisionError(AppError, ValueError):
    code = "stale_revision"


class ProcessingError(AppError, RuntimeError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


CODES = {
    "cancelled",
    "interrupted",
    "not_implemented",
    "missing_required_data",
    "stage_failed",
    "stale_revision",
    "insufficient_credits",
    "invalid_credentials",
    "rate_limited",
    "provider_timeout_or_connection",
    "provider_rejected_request",
    "invalid_model_response",
    "incomplete_model_response",
    "invalid_evidence",
    "model_unavailable",
    "provider_unavailable",
    "invalid_batch_partition",
    "unsupported_original",
    "duplicate_photo",
    "listing_edit_failed",
    "original_unavailable",
    "originals_too_large",
    "photo_count_out_of_range",
    "no_item_photos",
    "recognition_failed",
    "model_crashed",
    "model_timeout",
    "model_failed",
    "memory_limit",
    "disk_full",
    "storage_failed",
    "file_missing",
    "database_failed",
    "input_corrupt",
    "delivery_uncertain",
    "provider_uncertain",
    "invalid_input",
    "queue_full",
    "reminder_rejected",
    "already_running",
    "webhook_configured",
}


def error_code(error: BaseException) -> str:
    if isinstance(error, AppError):
        return error.code if error.code in CODES else "stage_failed"
    if isinstance(error, MemoryError):
        return "memory_limit"
    if isinstance(error, sqlite3.Error):
        return (
            "disk_full"
            if getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL
            else "database_failed"
        )
    if isinstance(error, FileNotFoundError):
        return "file_missing"
    if isinstance(error, OSError):
        return "disk_full" if error.errno == errno.ENOSPC else "storage_failed"
    return "stage_failed"
