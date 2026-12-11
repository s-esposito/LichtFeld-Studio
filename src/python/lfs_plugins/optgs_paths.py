# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The optgs library and model last chosen in the training panel, kept between sessions."""
import os

from _lfs_path_io import Path

from .persisted_settings import load_object, write_object

PROPS = ("optgs_library", "optgs_model")


def _settings_path():
    base = Path(os.environ.get("LFS_RESOLVED_DATA_DIR") or Path.home() / ".lichtfeld" / "data")
    return base / "optgs.json"


def remembered():
    """{prop: path} for each remembered file that still exists."""
    raw, _ = load_object(_settings_path())
    return {p: raw[p] for p in PROPS
            if isinstance(raw.get(p), str) and raw[p] and os.path.isfile(raw[p])}


def remember(prop, path):
    if prop not in PROPS:
        raise ValueError(prop)
    target = _settings_path()
    values, damaged = load_object(target)
    if values.get(prop) == path:
        return
    values[prop] = path
    write_object(target, values, damaged=damaged)


def fill_in(params):
    """Set each empty optgs path in params to the remembered one."""
    for prop, path in remembered().items():
        if not params.get(prop):
            params.set(prop, path)
