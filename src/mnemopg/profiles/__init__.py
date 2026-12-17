"""Public interface for collection retrieval profiles."""

from mnemopg.profiles.errors import ProfileError
from mnemopg.profiles.profile import RetrievalProfile
from mnemopg.profiles.service import activate_profile, profile_for

__all__ = ["ProfileError", "RetrievalProfile", "activate_profile", "profile_for"]
