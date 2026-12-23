"""DeFormer add-on for Subtitld: the voice and the background of a video, split by Meta's DeFormer.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

The package exists so the entry point can run both from source
(`python -m deformer_addon`) and as the frozen PyInstaller binary
(`bin/deformer-addon`).

ONNX Runtime's official builds send usage events to Microsoft unless told not
to before they load. This add-on promises that nothing leaves the machine, so
the switch is thrown here, ahead of every import of it.
"""

import os

os.environ['ORT_DISABLE_TELEMETRY'] = '1'

__version__ = '26.12.1'
ADDON_ID = 'deformer'
PROTOCOL_VERSION = 1
