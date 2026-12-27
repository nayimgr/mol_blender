"""ChimeraX commands for mol-blender. Load with `open /path/to/molblender_cmd.py`.

  molblender [models] [preset NAME] [output PATH] [width W] [height H] [rough true|false]
             [dssp true|false] [transparent true|false] [timeout SECONDS]
             [highlight CHAINS] [palette NAME] [rainbow true|false]
  molblender export PATH [models] [dssp true|false]

Exports the current scene to the renderer's data-only bundle and renders it
with the configured mol-blender CLI in a separate process. ChimeraX's Python
never imports the renderer.
"""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# ChimeraX sets __file__ to this script for `open file.py` and `runscript`.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from chimerax_bridge.export import build_render_payload  # noqa: E402


# ChimeraX only; the CLI, PyMOL and MCP keep the shared renderer default.
DEFAULT_PRESET = "crest_clay"


def config_root() -> Path:
    """Same resolution as mol_blender.config.config_root, without importing it."""
    return Path(os.environ.get("MOL_BLENDER_HOME", str(Path.home() / ".config" / "mol-blender"))).expanduser()


def renderer_command() -> list[str]:
    config_file = config_root() / "config.json"
    config = json.loads(config_file.read_text()) if config_file.exists() else {}
    python = config.get("local_python")
    if python:
        return [python, "-m", "mol_blender.cli"]
    executable = shutil.which("mol-blender")
    if executable:
        return [executable]
    raise RuntimeError("No renderer configured: run `mol-blender setup` (sets local_python) "
                       "or put mol-blender on PATH")


def renderer_environment() -> dict:
    """Like mol_blender.local_bridge.controller_environment: never leak ChimeraX's Python."""
    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__", "PYTHONNOUSERSITE"):
        env.pop(name, None)
    env["PYTHONPATH"] = str(_REPO_ROOT)
    return env


def render_command(bundle: Path, output: Path, *, preset=None, width=None, height=None,
                   rough=None, transparent=None, timeout=600.0, overrides=None) -> list[str]:
    command = renderer_command() + ["render", str(bundle), "-o", str(output), "--timeout", str(float(timeout))]
    if preset:
        command += ["--preset", preset]
    if width:
        command += ["--width", str(int(width))]
    if height:
        command += ["--height", str(int(height))]
    if rough is not None:
        command.append("--rough" if rough else "--no-rough")
    if transparent is not None:
        command.append("--transparent" if transparent else "--no-transparent")
    if overrides:
        command += ["--overrides-json", str(overrides)]
    return command


def scheme_overrides(payload, highlight=None, palette=None, rainbow=None) -> dict:
    """Style edits for presets with a chain_scheme (the flare_* and crest_* families)."""
    scheme = {}
    if highlight is not None:
        mapping = payload.get("provenance", {}).get("chain_mapping")
        chains = dict.fromkeys((r.structure.name, r.chain_id) for r in highlight)
        if not chains:
            raise ValueError("highlight matched no residues")
        missing = [f"{name}:{chain}" for name, chain in chains if mapping and f"{name}:{chain}" not in mapping]
        if missing:
            raise ValueError("highlight chains are not in the exported models: " + ", ".join(missing))
        scheme["highlight_chains"] = [mapping[f"{name}:{chain}"] if mapping else chain for name, chain in chains]
    if palette:
        scheme["highlight"] = palette
    if rainbow is not None:
        scheme["highlight_mode"] = "sequence" if rainbow else "chain"
    return {"geometry": {"chain_scheme": scheme}} if scheme else {}


def default_output(run_id: str) -> Path:
    root = Path(tempfile.gettempdir()) / "mol-blender-chimerax"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"render-{run_id}.png"


def _structures(models):
    return list(models) if models else None


def _log_image(session, path: Path) -> None:
    try:
        from PIL import Image
        image = Image.open(path)
        image.thumbnail((512, 512))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        data = base64.b64encode(buffer.getvalue()).decode("ascii")
        session.logger.info(f'<img src="data:image/png;base64,{data}"><br>'
                            f'<a href="file://{path}">{path}</a>', is_html=True)
    except Exception:
        session.logger.info(f"Rendered PNG: {path}")


def molblender_export(session, path, models=None, dssp=False):
    payload = build_render_payload(session, _structures(models), dssp=dssp)
    target = Path(path).expanduser().resolve()
    target.write_text(json.dumps(payload, allow_nan=False))
    for note in payload.get("provenance", {}).get("ignored_models", []):
        session.logger.warning("molblender: skipped " + note)
    session.logger.info(f"molblender bundle: {target}")
    return str(target)


def molblender(session, models=None, preset=DEFAULT_PRESET, output=None, width=None, height=None,
               rough=None, dssp=False, transparent=None, timeout=600.0, highlight=None, palette=None,
               rainbow=None):
    payload = build_render_payload(session, _structures(models), dssp=dssp)
    try:
        overrides = scheme_overrides(payload, highlight, palette, rainbow)
    except ValueError as exc:
        from chimerax.core.errors import UserError
        raise UserError(f"molblender: {exc}") from exc
    for note in payload.get("provenance", {}).get("ignored_models", []):
        session.logger.warning("molblender: skipped " + note)
    target = Path(output).expanduser().resolve() if output else default_output(payload["run_id"])
    target = target.with_suffix(".png")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chimerax-blender-") as temporary:
        bundle = Path(temporary) / "bundle.json"
        bundle.write_text(json.dumps(payload, allow_nan=False))
        overrides_file = None
        if overrides:
            overrides_file = Path(temporary) / "overrides.json"
            overrides_file.write_text(json.dumps(overrides))
        command = render_command(bundle, target, preset=preset, width=width, height=height,
                                 rough=rough, transparent=transparent, timeout=timeout, overrides=overrides_file)
        session.logger.status("molblender: rendering with Blender...")
        # Blocks ChimeraX until Blender finishes, like PyMOL's mol_blender command.
        result = subprocess.run(command, env=renderer_environment(), capture_output=True, text=True)
    if result.returncode:
        from chimerax.core.errors import UserError
        raise UserError("mol-blender render failed. Run `mol-blender setup` in the render "
                        "environment.\n" + result.stderr[-4000:])
    try:
        summary = json.loads(result.stdout)
    except ValueError:
        summary = {}
    _log_image(session, target)
    return summary or str(target)


def register_commands(logger):
    from chimerax.core.commands import (BoolArg, CmdDesc, FloatArg, PositiveIntArg, SaveFileNameArg,
                                        StringArg, register)
    from chimerax.atomic import AtomicStructuresArg, ResiduesArg
    render_desc = CmdDesc(
        optional=[("models", AtomicStructuresArg)],
        keyword=[("preset", StringArg), ("output", SaveFileNameArg), ("width", PositiveIntArg),
                 ("height", PositiveIntArg), ("rough", BoolArg), ("dssp", BoolArg),
                 ("transparent", BoolArg), ("timeout", FloatArg), ("highlight", ResiduesArg),
                 ("palette", StringArg), ("rainbow", BoolArg)],
        synopsis="Render the current scene with mol-blender")
    export_desc = CmdDesc(
        required=[("path", SaveFileNameArg)],
        optional=[("models", AtomicStructuresArg)],
        keyword=[("dssp", BoolArg)],
        synopsis="Write the current scene as a mol-blender bundle JSON")
    register("molblender", render_desc, molblender, logger=logger)
    register("molblender export", export_desc, molblender_export, logger=logger)


if "session" in globals():
    register_commands(globals()["session"].logger)
    globals()["session"].logger.info("Registered molblender and molblender export")
