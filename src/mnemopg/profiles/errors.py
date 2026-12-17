"""Errors from collection profile operations."""


class ProfileError(Exception):
    """A collection profile could not be read or activated."""

    retryable = False
