# Build environment for the Linux frozen add-on (tools/build_linux.sh builds it).
#
# Copyright (C) 2026 Subtitld contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# AlmaLinux 8.10, glibc 2.28, as for the other Subtitld add-ons. PyInstaller
# needs a Python with a shared libpython, and the image's /opt/python
# interpreters are static, so the distribution's Python 3.12 is installed:
# /usr/bin/python3.12.
FROM quay.io/pypa/manylinux_2_28_x86_64:2025.11.09-2

RUN dnf install -y --setopt=install_weak_deps=False python3.12 python3.12-pip python3.12-devel \
    && dnf clean all \
    && /usr/bin/python3.12 -c "import sysconfig, sys; sys.exit(0 if sysconfig.get_config_var('Py_ENABLE_SHARED') else '/usr/bin/python3.12 has no shared libpython')"
