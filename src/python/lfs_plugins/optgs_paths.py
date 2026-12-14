# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""The optgs library and model: those last chosen in the training panel, kept between sessions, and those
scripts/setup_optgs.sh installed, which the trainer uses when no path is set."""
import os

from _lfs_path_io import Path

from .persisted_settings import load_object, write_object

PROPS = ("optgs_library", "optgs_model")
INSTALLED = {"optgs_library": "liboptgs.so", "optgs_model": "model.gguf"}


def _data_dir():
    return Path(os.environ.get("LFS_RESOLVED_DATA_DIR") or Path.home() / ".lichtfeld" / "data")


def _settings_path():
    return _data_dir() / "optgs.json"


def installed(prop):
    """The file scripts/setup_optgs.sh installed for prop, or None."""
    path = _data_dir() / "optgs" / INSTALLED[prop]
    return str(path) if os.path.isfile(path) else None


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
