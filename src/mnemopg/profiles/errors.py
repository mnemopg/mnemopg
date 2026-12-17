"""Errors from collection profile operations."""


class ProfileError(Exception):
    """The selected profile could not be activated."""

    retryable = False
