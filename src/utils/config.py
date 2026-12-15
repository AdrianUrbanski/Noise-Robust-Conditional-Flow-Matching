import os
import re
import runpy
from pathlib import Path

import fiddle as fdl
from fiddle.codegen import codegen as fdl_codegen

# Matches lines like: root.foo.bar = <some.Class object at 0xdeadbeef>
_BROKEN_OBJECT_RE = re.compile(r'^(\s*\S+\s*=\s*)<\S+ object at 0x[0-9a-fA-F]+>\s*$')


def _patch_broken_config(text: str) -> str:
    """Replace unserializable object reprs in saved configs with None."""
    lines = []
    for line in text.splitlines(keepends=True):
        m = _BROKEN_OBJECT_RE.match(line)
        if m:
            lines.append(m.group(1) + 'None\n')
        else:
            lines.append(line)
    return ''.join(lines)


# Old TrainingConfig fields that now live on the `lightning_trainer` partial.
_OLD_TRAINER_FIELDS_RE = re.compile(r'\broot\.training_cfg\.(callbacks|max_steps|strategy|precision)\b')
_TRAINING_CFG_DEF_RE = re.compile(r'^(\s*)root\.training_cfg = fdl\.Config\(\S*TrainingConfig\)\s*$', re.MULTILINE)


def _migrate_training_cfg(text: str) -> str:
    """Move pre-refactor TrainingConfig fields onto a ``fdl.Partial(L.Trainer)``.

    Runs saved before the refactor set ``root.training_cfg.callbacks`` etc.
    directly; those names no longer exist on TrainingConfig.
    """
    if 'lightning_trainer' in text or not _OLD_TRAINER_FIELDS_RE.search(text):
        return text
    text = _OLD_TRAINER_FIELDS_RE.sub(r'root.training_cfg.lightning_trainer.\1', text)
    text, n = _TRAINING_CFG_DEF_RE.subn(
        r'\g<0>\n\1root.training_cfg.lightning_trainer = fdl.Partial(_lightning_compat.Trainer)',
        text, count=1,
    )
    if n == 0:
        raise ValueError("Old-schema config has no `root.training_cfg = fdl.Config(...TrainingConfig)` line.")
    return 'import lightning as _lightning_compat\n' + text


def parse_fiddle_config(config_path: str) -> fdl.Config:
    ns = runpy.run_path(config_path)
    if "build_config" not in ns:
        raise ValueError(
            "The provided .py file should define a function named `build_config`."
        )
    return ns["build_config"]()


def config_to_code(cfg: fdl.Config) -> str:
    """The resolved config as Python source defining ``build_config()``."""
    return "\n".join(fdl_codegen.codegen_dot_syntax(cfg).lines())


def run_config_path(run_name: str) -> Path:
    return Path("logs") / run_name / "config.py"


def save_run_config(code: str, run_name: str) -> Path:
    """Write the output of :func:`config_to_code` to ``logs/<run_name>/config.py``."""
    path = run_config_path(run_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Every DDP rank writes this file: replace it atomically.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(code)
    os.replace(tmp, path)
    return path


def validate_config_serializable(cfg: fdl.Config) -> None:
    """Raise if cfg contains non-fdl objects whose repr would break codegen roundtrip.

    Catches two failure modes:
    - SyntaxError: object repr is not valid Python (e.g. <DDPStrategy object at 0x...>)
    - NameError/other: repr is valid Python but the name isn't imported in generated code
      (e.g. RandomHorizontalFlip(p=0.5) with no import)
    """
    code_str = config_to_code(cfg)

    try:
        code = compile(code_str, "<config_codegen>", "exec")
    except SyntaxError as e:
        raise ValueError(
            "Config codegen produced invalid Python syntax. A non-fdl object with an "
            "unparseable repr (e.g. an nn.Module or Lightning strategy) was passed "
            "directly — wrap it in fdl.Config or fdl.Partial instead.\n"
            f"SyntaxError at line {e.lineno}: {e.msg}\n\n{code_str}"
        ) from e

    namespace: dict = {}
    try:
        exec(code, namespace)
        namespace["build_config"]()
    except Exception as e:
        raise ValueError(
            "Config codegen roundtrip failed. A non-fdl object was passed directly — "
            "wrap it in fdl.Config or fdl.Partial instead.\n"
            f"{type(e).__name__}: {e}\n\n{code_str}"
        ) from e


# Model arguments that no longer exist and never affected a result.
_REMOVED_ARGUMENTS = ("score_anchor_clamp",)


def _drop_removed_arguments(text: str) -> str:
    """Delete ``<node>.<arg> = ...`` lines for removed arguments from a saved config."""
    names = "|".join(_REMOVED_ARGUMENTS)
    return re.sub(rf"^[ \t]*\w+(?:\.\w+)*\.(?:{names})[ \t]*=.*\n", "", text, flags=re.MULTILINE)


def get_run_config(run_name: str) -> fdl.Config:
    """The config a run was trained with, read from ``logs/<run_name>/config.py``."""
    path = run_config_path(run_name)
    if not path.is_file():
        raise FileNotFoundError(f"No saved config for run {run_name!r}: {path} does not exist.")
    print(f"Loading config from: {path}")
    return _parse_saved_config(path.read_text(), str(path))


def _parse_saved_config(text: str, source: str) -> fdl.Config:
    """Run the code of a saved config, patching what older runs wrote."""
    # Back-compat: older runs saved configs with `get_config` instead of `build_config`.
    if "build_config" not in text and "get_config" in text:
        text = text.replace("get_config", "build_config")
    # Back-compat: older runs serialized live objects (e.g. DDPStrategy) as repr strings.
    text = _patch_broken_config(text)
    # Back-compat: runs from before callbacks/max_steps/precision/strategy moved
    # into TrainingConfig.lightning_trainer.
    text = _migrate_training_cfg(text)
    # Back-compat: drop model arguments that have since been removed.
    text = _drop_removed_arguments(text)

    # Back-compat: stale configs may reference names that were never imported
    # (e.g. `root.transform = RandomHorizontalFlip(p=0.5)` with no import statement).
    # Patch each undefined name to None and retry until clean or no progress.
    for _ in range(20):
        namespace: dict = {"__name__": "saved_config"}
        exec(compile(text, source, "exec"), namespace)
        if "build_config" not in namespace:
            raise ValueError(f"{source} does not define build_config().")
        try:
            return namespace["build_config"]()
        except NameError as e:
            m = re.search(r"name '([^']+)' is not defined", str(e))
            if not m:
                raise
            patched = re.sub(
                r'^(\s*\S+\s*=\s*)' + re.escape(m.group(1)) + r'\(.*\)\s*$',
                r'\g<1>None',
                text,
                flags=re.MULTILINE,
            )
            if patched == text:
                raise  # name appears but not in a patchable position
            text = patched
    raise RuntimeError(f"Could not resolve all NameErrors in {source}")
