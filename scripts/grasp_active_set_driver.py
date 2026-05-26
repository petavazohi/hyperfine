#!/usr/bin/env python3
"""Drive one GRASP state through staged active-set calculations.

Input is a single-state JSON file.  The top-level ``name`` is both the
calculation directory and default output-file prefix.  The driver writes the
interactive input transcripts next to each calculation, supports GRASP MPI
executables, generates isodata with rnucleus, skips completed stages on restart,
and retries unstable rmcdhf optimizations with cumulative orbital growth.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


EXECUTABLES = {
    "rnucleus": "rnucleus",
    "rcsfgenerate": "rcsfgenerate",
    "rangular": "rangular",
    "rwfnestimate": "rwfnestimate",
    "rmcdhf": "rmcdhf",
    "rsave": "rsave",
    "jj2lsj": "jj2lsj",
    "rlevels": "rlevels",
    "rhfs": "rhfs",
}

MPI_EXECUTABLES = {
    "rangular": "rangular_mpi",
    "rmcdhf": "rmcdhf_mpi",
}

SUCCESS_MARKERS = ("Execution complete", "Execution Complete", "Created ")
FAILURE_MARKERS = ("error", "forrtl", "segmentation fault", "traceback", "failed", "killed")
NONFINITE_RE = re.compile(r"(?<![A-Za-z])(?:NaN|Infinity|Inf)(?![A-Za-z])", re.IGNORECASE)
@dataclass(frozen=True)
class CommandResult:
    ok: bool
    returncode: int
    output_path: Path
    reason: str


class GraspDriverError(RuntimeError):
    pass


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        config = json.load(fh)
    if not isinstance(config, dict):
        raise GraspDriverError("Top-level JSON value must be an object.")
    if "states" in config:
        raise GraspDriverError("Use one input file per state. Move one item from 'states' to the top level.")
    if "stages" not in config:
        raise GraspDriverError("Input file must describe one state and include a 'stages' list.")
    if not config.get("name"):
        raise GraspDriverError("Input file must include a top-level 'name'.")
    return config


def ensure_list(value: Any, field: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise GraspDriverError(f"{field} must be a list.")
    return value


def resolve_path(base: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


def command_argv(config: dict[str, Any], program: str) -> list[str]:
    mpi = config.get("mpi") or {}
    use_mpi = bool(mpi.get("enabled")) and program in set(mpi.get("programs", MPI_EXECUTABLES))
    executable = MPI_EXECUTABLES.get(program, EXECUTABLES[program]) if use_mpi else EXECUTABLES[program]

    if use_mpi:
        launcher = [str(mpi.get("launcher", "mpirun"))]
        processes = mpi.get("processes")
        if processes:
            launcher.extend(["-np", str(processes)])
        return launcher + [executable]
    return [executable]


def serial_command_argv(program: str) -> list[str]:
    return [EXECUTABLES[program]]


def build_env(config: dict[str, Any]) -> dict[str, str] | None:
    additions = config.get("env")
    if not additions:
        return None
    env = os.environ.copy()
    for key, value in additions.items():
        env[str(key)] = str(value)
    return env


def stage_env(base_env: dict[str, str] | None, stage_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    if base_env:
        env.update(base_env)
    mpi_tmp = stage_dir / "mpi_tmp"
    if mpi_tmp.exists():
        shutil.rmtree(mpi_tmp)
    mpi_tmp.mkdir(parents=True, exist_ok=True)
    env["MPI_TMP"] = str(mpi_tmp)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("MKL_DYNAMIC", "FALSE")
    return env


def run_program(
    *,
    program: str,
    argv: list[str],
    cwd: Path,
    input_text: str,
    input_path: Path,
    output_path: Path,
    dry_run: bool,
    env: dict[str, str] | None,
) -> CommandResult:
    input_path.write_text(input_text, encoding="utf-8")
    if dry_run:
        output_path.write_text("dry-run\n", encoding="utf-8")
        return CommandResult(True, 0, output_path, "dry-run")

    with input_path.open("rb") as stdin, output_path.open("wb") as stdout:
        proc = subprocess.run(
            argv,
            cwd=str(cwd),
            stdin=stdin,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )

    text = output_path.read_text(encoding="utf-8", errors="replace")
    reason = classify_output(program, proc.returncode, text)
    return CommandResult(reason == "ok", proc.returncode, output_path, reason)


def run_program_with_serial_fallback(
    *,
    program: str,
    config: dict[str, Any],
    cwd: Path,
    input_text: str,
    input_path: Path,
    output_path: Path,
    dry_run: bool,
    env: dict[str, str] | None,
) -> CommandResult:
    backup = cwd / f"{input_path.stem}.rwfn.inp.before_attempt"
    rwfn_inp = cwd / "rwfn.inp"
    if uses_mpi(config, program) and rwfn_inp.exists():
        shutil.copy2(rwfn_inp, backup)

    result = run_program(
        program=program,
        argv=command_argv(config, program),
        cwd=cwd,
        input_text=input_text,
        input_path=input_path,
        output_path=output_path,
        dry_run=dry_run,
        env=env,
    )
    mpi = config.get("mpi") or {}
    if result.ok or dry_run or not uses_mpi(config, program) or not mpi.get("serial_fallback", False):
        return result

    serial_output = output_path.with_name(f"{output_path.stem}_serial{output_path.suffix}")
    print(f"[{cwd.parent.name}:{cwd.name}] {program}_mpi failed; retrying serial {program}")
    if backup.exists():
        shutil.copy2(backup, rwfn_inp)
    return run_program(
        program=program,
        argv=serial_command_argv(program),
        cwd=cwd,
        input_text=input_text,
        input_path=input_path,
        output_path=serial_output,
        dry_run=dry_run,
        env=env,
    )


def uses_mpi(config: dict[str, Any], program: str) -> bool:
    mpi = config.get("mpi") or {}
    return bool(mpi.get("enabled")) and program in set(mpi.get("programs", MPI_EXECUTABLES))


def classify_output(program: str, returncode: int, text: str) -> str:
    lowered = text.lower()
    if returncode != 0:
        return f"{program} exited with status {returncode}"
    nonfinite = first_nonfinite_line(text)
    if nonfinite:
        return f"{program} output contains non-finite value: {nonfinite}"
    for marker in FAILURE_MARKERS:
        if marker in lowered:
            return f"{program} output contains failure marker {marker!r}"
    if text and any(marker in text for marker in SUCCESS_MARKERS):
        return "ok"
    return "ok"


def first_nonfinite_line(text: str) -> str | None:
    for number, line in enumerate(text.splitlines(), start=1):
        if NONFINITE_RE.search(line):
            return f"line {number}: {line.strip()}"
    return None


def completed_output(output_path: Path) -> bool:
    if not output_path.exists():
        return False
    text = output_path.read_text(encoding="utf-8", errors="replace")
    return classify_output(output_path.stem, 0, text) == "ok"


def copy_if_needed(src: Path | None, dst_dir: Path, name: str) -> Path | None:
    if src is None:
        return None
    if not src.exists():
        raise GraspDriverError(f"Missing {name}: {src}")
    dst = dst_dir / src.name
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return dst


def rnucleus_input(nucleus: dict[str, Any]) -> str:
    if "input" in nucleus:
        value = nucleus["input"]
        return "\n".join(str(item) for item in value).rstrip("\n") + "\n" if isinstance(value, list) else str(value)
    required = ["z", "a", "mass", "spin", "dipole_moment", "quadrupole_moment"]
    missing = [key for key in required if key not in nucleus]
    if missing:
        raise GraspDriverError(f"nucleus is missing required fields: {', '.join(missing)}")
    return "\n".join(
        [
            str(nucleus["z"]),
            str(nucleus["a"]),
            str(nucleus.get("default_radius", "n")),
            str(nucleus["mass"]),
            str(nucleus["spin"]),
            str(nucleus["dipole_moment"]),
            str(nucleus["quadrupole_moment"]),
            "",
        ]
    )


def ensure_isodata(
    *,
    repo_root: Path,
    config: dict[str, Any],
    state_dir: Path,
    dry_run: bool,
    env: dict[str, str] | None,
) -> None:
    if (state_dir / "isodata").exists():
        return
    copied = copy_if_needed(resolve_path(repo_root, config.get("isodata")), state_dir, "isodata")
    if copied:
        return
    nucleus = config.get("nucleus")
    if not nucleus:
        raise GraspDriverError("No isodata found. Provide 'nucleus' data or an 'isodata' path.")
    print(f"[{config['name']}] generating isodata with rnucleus")
    result = run_program(
        program="rnucleus",
        argv=command_argv(config, "rnucleus"),
        cwd=state_dir,
        input_text=rnucleus_input(nucleus),
        input_path=state_dir / "rnucleus.inp",
        output_path=state_dir / "rnucleus.out",
        dry_run=dry_run,
        env=env,
    )
    if not result.ok:
        raise GraspDriverError(f"rnucleus failed: {result.reason}")
    if not dry_run and not (state_dir / "isodata").exists():
        raise GraspDriverError("rnucleus completed but did not create isodata")


def ensure_stage_isodata(state_dir: Path, stage_dir: Path, dry_run: bool) -> None:
    if (stage_dir / "isodata").exists():
        return
    src = state_dir / "isodata"
    if src.exists():
        shutil.copy2(src, stage_dir / "isodata")
    elif not dry_run:
        raise GraspDriverError(f"Missing isodata in {state_dir}")


def rcsfgenerate_input(stage: dict[str, Any]) -> str:
    configs = ensure_list(stage.get("configurations"), "stage.configurations")
    if not configs:
        raise GraspDriverError(f"Stage {stage.get('name')} has no configurations.")
    return "\n".join(
        [
            str(stage.get("ordering", "*")),
            str(stage.get("core", 0)),
            *(str(c) for c in configs),
            "",
            str(stage["active_set"]),
            str(stage["j_range"]),
            str(stage.get("excitations", 2)),
            "n",
            "",
        ]
    )


def rwfnestimate_input(stage: dict[str, Any], previous_wfn: str | None) -> str:
    steps = stage.get("estimate_steps")
    if steps is None:
        steps = (
            [{"method": 1, "file": previous_wfn, "orbitals": "*"}, {"method": 2, "orbitals": "*"}]
            if previous_wfn
            else [{"method": 2, "orbitals": "*"}]
        )

    lines = [str(stage.get("rwfnestimate_default", "y"))]
    for step in ensure_list(steps, "stage.estimate_steps"):
        method = int(step.get("method", 2))
        lines.append(str(method))
        if method == 1:
            lines.append(str(step.get("file") or previous_wfn or ""))
        lines.append(str(step.get("orbitals", "*")))
        if method == 4:
            lines.append(str(step.get("z_increase", 0)))
    lines.append("")
    return "\n".join(lines)


def rmcdhf_input(stage: dict[str, Any], vary_orbitals: str | list[str], cycles: int | None = None) -> str:
    asf = stage.get("asf_serials", "1")
    varied = ",".join(vary_orbitals) if isinstance(vary_orbitals, list) else str(vary_orbitals)
    lines = [str(stage.get("rmcdhf_default", "y")), multiline_field(asf)]
    if "level_weights" in stage:
        lines.append(str(stage["level_weights"]))
    lines.extend([varied, str(stage.get("spectroscopic_orbitals", "")), str(cycles or stage.get("max_cycles", 100)), ""])
    return "\n".join(lines)


def multiline_field(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    return str(value).rstrip("\n")


def simple_name_input(name: str, extra: list[str] | None = None) -> str:
    lines = [name]
    if extra:
        lines.extend(extra)
    lines.append("")
    return "\n".join(lines)


def active_relativistic_orbitals(active_set: str) -> list[str]:
    orbitals: list[str] = []
    for raw in active_set.split(","):
        orbital = raw.strip()
        if not orbital:
            continue
        angular = re.sub(r"^\d+", "", orbital)
        if angular in {"p", "d", "f", "g", "h", "i", "k", "l", "m"}:
            orbitals.extend([f"{orbital}-", orbital])
        else:
            orbitals.append(orbital)
    return orbitals


def parse_orbitals(value: str | list[str] | None, active_set: str) -> list[str]:
    if value is None:
        return active_relativistic_orbitals(active_set)
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if str(value).strip() == "*":
        return ["*"]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_estimated_orbitals(output_path: Path) -> list[str]:
    if not output_path.exists():
        return []
    orbitals: list[str] = []
    for line in output_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 7 and parts[-1] in {"T-F", "S-H"} and re.match(r"^\d+[a-z]+-?$", parts[0]):
            orbitals.append(parts[0])
    return orbitals


def merge_orbitals(first: list[str], second: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for orbital in first + second:
        if orbital not in seen:
            merged.append(orbital)
            seen.add(orbital)
    return merged


def ordered_estimated_then_requested(estimated: list[str], requested: list[str]) -> list[str]:
    requested_set = set(requested)
    extra_groups = [group for group in orbital_groups(estimated) if not all(orbital in requested_set for orbital in group)]
    extra_groups.sort(key=orbital_group_sort_key)
    ordered_extra = [orbital for group in extra_groups for orbital in group]
    return merge_orbitals(ordered_extra, requested)


def orbital_group_sort_key(group: list[str]) -> tuple[int, int]:
    first = group[0]
    match = re.match(r"^(\d+)([a-z]+)-?$", first)
    if not match:
        return (0, 99)
    n = int(match.group(1))
    angular = match.group(2)
    angular_rank = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5, "i": 6}.get(angular, 99)
    return (-n, angular_rank)


def cumulative_orbital_sets(stage: dict[str, Any], orbitals: list[str] | None = None) -> list[list[str]]:
    selected = orbitals if orbitals is not None else parse_orbitals(stage.get("vary_orbitals"), str(stage["active_set"]))
    if selected == ["*"]:
        selected = active_relativistic_orbitals(str(stage["active_set"]))
    groups = orbital_groups(selected)
    cumulative: list[list[str]] = []
    current: list[str] = []
    for group in groups:
        current.extend(group)
        cumulative.append(current.copy())
    return cumulative


def orbital_groups(orbitals: list[str]) -> list[list[str]]:
    groups: list[list[str]] = []
    index = 0
    while index < len(orbitals):
        orbital = orbitals[index]
        match = re.match(r"^(\d+[a-z]+)-$", orbital)
        if match and index + 1 < len(orbitals) and orbitals[index + 1] == match.group(1):
            groups.append([orbital, orbitals[index + 1]])
            index += 2
            continue
        groups.append([orbital])
        index += 1
    return groups


def stage_save_name(config: dict[str, Any], stage: dict[str, Any]) -> str:
    return str(stage.get("save_name", f"{config['name']}_{stage['name']}"))


def stage_missing_outputs(state_dir: Path, config: dict[str, Any], stage: dict[str, Any]) -> list[Path]:
    save_name = stage_save_name(config, stage)
    required = [state_dir / f"{save_name}.w", state_dir / f"{save_name}.c", state_dir / f"{save_name}.m"]
    post = stage.get("postprocess", {})
    if post.get("rhfs"):
        required.append(state_dir / f"{save_name}.h")
    if post.get("jj2lsj"):
        required.append(state_dir / f"{save_name}.lsj.lbl")
    return [path for path in required if not path.exists()]


def stage_complete(state_dir: Path, config: dict[str, Any], stage: dict[str, Any]) -> bool:
    return not stage_missing_outputs(state_dir, config, stage)


def find_previous_wfn(repo_root: Path, state_dir: Path, config: dict[str, Any], stages: list[dict[str, Any]], index: int) -> Path | None:
    stage = stages[index]
    explicit = resolve_path(repo_root, stage.get("previous_wfn") or config.get("previous_wfn"))
    if explicit:
        return explicit
    for prev in reversed(stages[:index]):
        candidate = state_dir / str(prev["name"]) / f"{stage_save_name(config, prev)}.w"
        if candidate.exists():
            return candidate
    for stage_dir in sorted(state_dir.iterdir(), reverse=True) if state_dir.exists() else []:
        candidate = stage_dir / f"{config['name']}_{stage_dir.name}.w"
        if candidate.exists():
            return candidate
    for name in ("rwfn.out", "rwfn.inp"):
        candidate = state_dir / name
        if candidate.exists():
            return candidate
    return None


def localize_previous_wfn(src: Path | None, state_dir: Path) -> str | None:
    copied = copy_if_needed(src, state_dir, "previous wavefunction")
    return copied.name if copied else None


def promote_outputs(state_dir: Path, save_name: str) -> None:
    mapping = {"rwfn.out": ".w", "rmix.out": ".m", "rmcdhf.sum": ".sum", "rmcdhf.log": ".log", "rcsf.out": ".c"}
    for src_name, suffix in mapping.items():
        src = state_dir / src_name
        dst = state_dir / f"{save_name}{suffix}"
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


def require_file(path: Path, context: str) -> None:
    if not path.exists():
        raise GraspDriverError(f"Missing {context}: {path}")


def count_csfs(state_dir: Path) -> int | None:
    text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in [state_dir / "rcsfgenerate.log", state_dir / "rcsf.out"]
        if path.exists()
    )
    values = [int(match.group(1)) for match in re.finditer(r"\b(\d+)\s+CSFs?\b", text, re.IGNORECASE)]
    values.extend(int(match.group(1)) for match in re.finditer(r"\b\d+\s+[\d/]+[+-]\s+(\d+)\b", text))
    return sum(values) if values else None


def run_stage(
    *,
    repo_root: Path,
    state_dir: Path,
    config: dict[str, Any],
    stages: list[dict[str, Any]],
    index: int,
    dry_run: bool,
    env: dict[str, str] | None,
) -> None:
    stage = stages[index]
    label = str(stage["name"])
    save_name = stage_save_name(config, stage)
    stage_dir = state_dir / label
    stage_dir.mkdir(parents=True, exist_ok=True)
    env = stage_env(env, stage_dir)

    if not dry_run:
        missing_outputs = stage_missing_outputs(stage_dir, config, stage)
        if not missing_outputs:
            print(f"[{config['name']}:{label}] already complete; skipping")
            return
        if any(stage_dir.iterdir()):
            missing = ", ".join(path.name for path in missing_outputs)
            print(f"[{config['name']}:{label}] incomplete; missing {missing}; rerunning")

    ensure_stage_isodata(state_dir, stage_dir, dry_run)
    previous_name = localize_previous_wfn(find_previous_wfn(repo_root, state_dir, config, stages, index), stage_dir)
    print(f"[{config['name']}:{label}] running in {stage_dir}")

    result = run_program(
        program="rcsfgenerate",
        argv=command_argv(config, "rcsfgenerate"),
        cwd=stage_dir,
        input_text=rcsfgenerate_input(stage),
        input_path=stage_dir / f"rcsfgenerate_{label}.inp",
        output_path=stage_dir / f"rcsfgenerate_{label}.out",
        dry_run=dry_run,
        env=env,
    )
    if not result.ok:
        raise GraspDriverError(f"rcsfgenerate failed for {label}: {result.reason}")

    if not dry_run:
        require_file(stage_dir / "rcsf.out", "rcsfgenerate output")
        shutil.copy2(stage_dir / "rcsf.out", stage_dir / "rcsf.inp")

    max_csfs = stage.get("max_csfs")
    ncsf = None if dry_run else count_csfs(stage_dir)
    if max_csfs and ncsf and ncsf > int(max_csfs):
        raise GraspDriverError(f"{label} generated {ncsf} CSFs, above max_csfs={max_csfs}")

    result = run_program(
        program="rangular",
        argv=command_argv(config, "rangular"),
        cwd=stage_dir,
        input_text=str(stage.get("full_interaction", "y")) + "\n",
        input_path=stage_dir / f"rangular_{label}.inp",
        output_path=stage_dir / f"rangular_{label}.out",
        dry_run=dry_run,
        env=env,
    )
    if not result.ok:
        raise GraspDriverError(f"rangular failed for {label}: {result.reason}")

    result = run_program(
        program="rwfnestimate",
        argv=command_argv(config, "rwfnestimate"),
        cwd=stage_dir,
        input_text=rwfnestimate_input(stage, previous_name),
        input_path=stage_dir / f"rwfnestimate_{label}.inp",
        output_path=stage_dir / f"rwfnestimate_{label}.out",
        dry_run=dry_run,
        env=env,
    )
    if not result.ok:
        raise GraspDriverError(f"rwfnestimate failed for {label}: {result.reason}")

    requested_orbitals = parse_orbitals(stage.get("vary_orbitals"), str(stage["active_set"]))
    include_estimated = requested_orbitals != ["*"] and stage.get("include_estimated_orbitals", True)
    estimated_orbitals = [] if dry_run or not include_estimated else parse_estimated_orbitals(result.output_path)
    varied_orbitals = ordered_estimated_then_requested(estimated_orbitals, requested_orbitals)
    varied: str | list[str] = "*" if requested_orbitals == ["*"] else varied_orbitals
    if estimated_orbitals:
        print(f"[{config['name']}:{label}] including estimated orbitals: {','.join(estimated_orbitals)}")
    result = run_rmcdhf_with_retries(
        config=config,
        state_dir=stage_dir,
        stage=stage,
        label=label,
        varied=varied,
        dry_run=dry_run,
        env=env,
    )
    if not result.ok:
        raise GraspDriverError(f"rmcdhf failed for {label}: {result.reason}")

    result = run_program(
        program="rsave",
        argv=command_argv(config, "rsave") + [save_name],
        cwd=stage_dir,
        input_text="",
        input_path=stage_dir / f"rsave_{label}.inp",
        output_path=stage_dir / f"rsave_{label}.out",
        dry_run=dry_run,
        env=env,
    )
    if not dry_run and not result.ok:
        promote_outputs(stage_dir, save_name)

    run_postprocess(config, stage_dir, stage, label, save_name, dry_run, env)


def run_rmcdhf_with_retries(
    *,
    config: dict[str, Any],
    state_dir: Path,
    stage: dict[str, Any],
    label: str,
    varied: str | list[str],
    dry_run: bool,
    env: dict[str, str] | None,
) -> CommandResult:
    orbitals = parse_orbitals(varied, str(stage["active_set"]))
    orbital_units = orbital_groups(orbitals) if orbitals != ["*"] else [["*"]]
    cumulative_threshold = int(stage.get("cumulative_threshold", 4))
    if orbitals != ["*"] and len(orbitals) > cumulative_threshold:
        print(f"[{config['name']}:{label}] {len(orbitals)} orbitals requested; using cumulative rmcdhf updates over {len(orbital_units)} groups")
        return run_rmcdhf_cumulative(
            config=config,
            state_dir=state_dir,
            stage=stage,
            label=label,
            orbitals=orbitals,
            dry_run=dry_run,
            env=env,
        )

    result = run_program_with_serial_fallback(
        program="rmcdhf",
        config=config,
        cwd=state_dir,
        input_text=rmcdhf_input(stage, varied),
        input_path=state_dir / f"rmcdhf_{label}.inp",
        output_path=state_dir / f"rmcdhf_{label}.out",
        dry_run=dry_run,
        env=env,
    )
    if result.ok or not stage.get("split_on_failure", True):
        return result

    print(f"[{config['name']}:{label}] rmcdhf failed; retrying with cumulative orbital updates")
    return run_rmcdhf_cumulative(
        config=config,
        state_dir=state_dir,
        stage=stage,
        label=label,
        orbitals=orbitals,
        dry_run=dry_run,
        env=env,
    )


def run_rmcdhf_cumulative(
    *,
    config: dict[str, Any],
    state_dir: Path,
    stage: dict[str, Any],
    label: str,
    orbitals: list[str],
    dry_run: bool,
    env: dict[str, str] | None,
) -> CommandResult:
    sets = cumulative_orbital_sets(stage, orbitals)
    if not sets:
        raise GraspDriverError(f"{label} has no orbitals to vary.")
    last = CommandResult(False, 0, state_dir / f"rmcdhf_{label}.out", "not run")
    last_good_wfn = state_dir / "rwfn.inp"
    refined_groups: set[int] = set()
    number = 1
    while number <= len(sets):
        orbitals = sets[number - 1]
        suffix = f"{label}_cum{number:02d}"
        last = run_program_with_serial_fallback(
            program="rmcdhf",
            config=config,
            cwd=state_dir,
            input_text=rmcdhf_input(stage, orbitals, cycles=int(stage.get("retry_cycles", stage.get("max_cycles", 80)))),
            input_path=state_dir / f"rmcdhf_{suffix}.inp",
            output_path=state_dir / f"rmcdhf_{suffix}.out",
            dry_run=dry_run,
            env=env,
        )
        if not last.ok:
            if is_nonfinite_failure(last) and number not in refined_groups:
                refined_groups.add(number)
                checkpoint = state_dir / f"rwfn_{label}_cum{number - 1:02d}.ok"
                if not dry_run and checkpoint.exists():
                    shutil.copy2(checkpoint, last_good_wfn)
                group = orbital_groups(orbitals)[-1]
                print(
                    f"[{config['name']}:{label}] non-finite values in cumulative step {number}; "
                    f"optimizing only {','.join(group)} before retry"
                )
                single = run_rmcdhf_single_group(
                    config=config,
                    state_dir=state_dir,
                    stage=stage,
                    label=label,
                    number=number,
                    orbitals=group,
                    dry_run=dry_run,
                    env=env,
                )
                if not single.ok:
                    return single
                if not dry_run and (state_dir / "rwfn.out").exists():
                    shutil.copy2(state_dir / "rwfn.out", last_good_wfn)
                    shutil.copy2(state_dir / "rwfn.out", state_dir / f"rwfn_{label}_solo{number:02d}.ok")
                continue

            checkpoint = state_dir / f"rwfn_{label}_cum{number - 1:02d}.ok"
            if not dry_run and checkpoint.exists():
                shutil.copy2(checkpoint, last_good_wfn)
                return CommandResult(
                    False,
                    last.returncode,
                    last.output_path,
                    f"{last.reason}; restored {checkpoint.name} to rwfn.inp",
                )
            return last
        if not dry_run and (state_dir / "rwfn.out").exists():
            shutil.copy2(state_dir / "rwfn.out", state_dir / "rwfn.inp")
            shutil.copy2(state_dir / "rwfn.out", state_dir / f"rwfn_{label}_cum{number:02d}.ok")
        number += 1
    return last


def is_nonfinite_failure(result: CommandResult) -> bool:
    return "non-finite value" in result.reason


def run_rmcdhf_single_group(
    *,
    config: dict[str, Any],
    state_dir: Path,
    stage: dict[str, Any],
    label: str,
    number: int,
    orbitals: list[str],
    dry_run: bool,
    env: dict[str, str] | None,
) -> CommandResult:
    suffix = f"{label}_solo{number:02d}"
    return run_program_with_serial_fallback(
        program="rmcdhf",
        config=config,
        cwd=state_dir,
        input_text=rmcdhf_input(stage, orbitals, cycles=int(stage.get("solo_cycles", stage.get("retry_cycles", stage.get("max_cycles", 80))))),
        input_path=state_dir / f"rmcdhf_{suffix}.inp",
        output_path=state_dir / f"rmcdhf_{suffix}.out",
        dry_run=dry_run,
        env=env,
    )


def run_postprocess(
    config: dict[str, Any],
    state_dir: Path,
    stage: dict[str, Any],
    label: str,
    save_name: str,
    dry_run: bool,
    env: dict[str, str] | None,
) -> None:
    post = stage.get("postprocess", {})
    if post.get("jj2lsj"):
        run_program(
            program="jj2lsj",
            argv=command_argv(config, "jj2lsj"),
            cwd=state_dir,
            input_text=simple_name_input(save_name, post.get("jj2lsj_input", ["n", "n", "y"])),
            input_path=state_dir / f"jj2lsj_{label}.inp",
            output_path=state_dir / f"jj2lsj_{label}.out",
            dry_run=dry_run,
            env=env,
        )
    if post.get("rlevels"):
        result = run_program(
            program="rlevels",
            argv=command_argv(config, "rlevels") + [f"{save_name}.m"],
            cwd=state_dir,
            input_text="",
            input_path=state_dir / f"rlevels_{label}.inp",
            output_path=state_dir / f"rlevels_{label}.out",
            dry_run=dry_run,
            env=env,
        )
        if not dry_run and result.output_path.exists():
            shutil.copy2(result.output_path, state_dir / f"{save_name}.levels")
    if post.get("rhfs"):
        run_program(
            program="rhfs",
            argv=command_argv(config, "rhfs"),
            cwd=state_dir,
            input_text="\n".join(str(item) for item in post.get("rhfs_input", ["y", save_name, "n"])) + "\n",
            input_path=state_dir / f"rhfs_{label}.inp",
            output_path=state_dir / f"rhfs_{label}.out",
            dry_run=dry_run,
            env=env,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="single-state JSON workflow file")
    parser.add_argument("--dry-run", action="store_true", help="write GRASP input transcripts without running GRASP")
    args = parser.parse_args(argv)

    repo_root = Path.cwd().resolve()
    config = load_config(args.input.resolve())
    state_dir = repo_root / str(config["name"])
    state_dir.mkdir(parents=True, exist_ok=True)
    env = build_env(config)
    stages = ensure_list(config.get("stages"), "stages")

    ensure_isodata(repo_root=repo_root, config=config, state_dir=state_dir, dry_run=args.dry_run, env=env)
    for index, _stage in enumerate(stages):
        run_stage(
            repo_root=repo_root,
            state_dir=state_dir,
            config=config,
            stages=stages,
            index=index,
            dry_run=args.dry_run,
            env=env,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GraspDriverError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
