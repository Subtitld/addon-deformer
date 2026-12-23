"""What can go wrong, by what the host is told.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later
"""


class Cancelled(Exception):
    """The request was cancelled."""


class DownloadError(Exception):
    """The weights could not be fetched or did not check out."""


class Failed(Exception):
    """A failure with a message for the user: no audio track, ffmpeg missing, ..."""
