"""Compatibility import for the public chat client API."""

import sys

from providers import chat

sys.modules[__name__] = chat
