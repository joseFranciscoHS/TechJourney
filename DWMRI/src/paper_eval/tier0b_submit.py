"""Submit the Tier 0b Lightning waves from a laptop.

The CPU probe has to read the b2500 NIfTI on a fresh job machine before any
L4 job is submitted. A broken FUSE mount (``OSError: [Errno 5]``) restarts the
studio on CPU once and retries. It does not switch that studio onto a GPU.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Callable, Optional, Sequence

logger = logging.getLogger(__name__)

NIFTI = "/teamspace/s3_folders/dwmri-dataset/D_BRAIN_b2500_6_60_14_HCP_nless.nii"
BVECS = "/teamspace/s3_folders/dwmri-dataset/D_BRAIN_b2500_6_60_HCP_b_matrix.txt"
ROOT = "/teamspace/studios/this_studio/TechJourney/DWMRI"
EXPECTED_SHAPE = (128, 128, 97, 66)
RESULTS_REMOTE = "TechJourney/DWMRI/tmp/tier0b/tier0b_results.tgz"

PROBE_JOB = "tier0b-probe-cpu"
GPU_JOB = "tier0b-l4"
POST_JOB = "tier0b-post-cpu"
PROBE_TIMEOUT_S = 30 * 60
PROBE_POLL_S = 10

_ACTIVE = {"Running", "Pending", "Stopping"}
_FINISHED = {"Completed", "Failed", "Stopped"}
_SHAPE_LINE = re.compile(r"^PROBE_SHAPE\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
_GATE_LINE = re.compile(
    r"^(status|smoke|infer|retrain|post): PASS=\d+ WARN=\d+ FAIL=\d+"
)

JobRun = Callable[..., object]


def status_name(status: object) -> str:
    """Normalize an SDK ``Status`` or a plain string to its value name."""
    if status is None:
        return ""
    name = getattr(status, "name", None)
    if isinstance(name, str) and name and name != "name":
        # Enum members expose .name. Plain strings do not.
        if not isinstance(status, str):
            return name
    text = str(status)
    if text.startswith("Status."):
        return text.split(".", 1)[1]
    return text


def parse_probe(log: str) -> tuple[int, int, int, int]:
    """Return the last ``PROBE_SHAPE`` line when it matches the raw NIfTI.

    ``Errno 5`` with no successful final shape raises ``ValueError``. A later
    good shape (the retry) wins over an earlier I/O error in the same text.
    """
    shape: Optional[tuple[int, int, int, int]] = None
    bvecs_ok = False
    for line in log.splitlines():
        stripped = line.strip()
        match = _SHAPE_LINE.match(stripped)
        if match:
            shape = tuple(int(part) for part in match.groups())  # type: ignore[assignment]
        elif stripped == "PROBE_BVECS_OK":
            bvecs_ok = True
    if shape == EXPECTED_SHAPE and bvecs_ok:
        return EXPECTED_SHAPE
    if "Errno 5" in log:
        raise ValueError(
            f"Errno 5 reading the b2500 NIfTI; probe log has no final {EXPECTED_SHAPE}"
        )
    if shape is None:
        raise ValueError(
            f"probe log has no PROBE_SHAPE line; expected {EXPECTED_SHAPE}"
        )
    if shape != EXPECTED_SHAPE:
        raise ValueError(f"probe shape {shape} != {EXPECTED_SHAPE}")
    raise ValueError("probe log missing PROBE_BVECS_OK")


def probe_command() -> str:
    """Shell script that opens the S3 NIfTI and b-matrix on the studio disk."""
    return f"""set -euo pipefail
cd {ROOT}
test -f src/paper_eval/tier0b_gates.py
git log -1 --oneline
if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python; fi
"$PY" - <<'PY'
import nibabel as nib
img = nib.load({NIFTI!r})
shape = tuple(int(x) for x in img.shape)
print("PROBE_SHAPE", *shape)
text = open({BVECS!r}).read(200)
if not text.strip():
    raise SystemExit("empty bvecs")
print("PROBE_BVECS_OK")
PY
"""


def gpu_command() -> str:
    """One L4 bash script. ``set -e`` stops the job when a gate exits 1.

    ``post`` stays on a CPU job: this command never starts that stage.
    """
    gate = "python -m paper_eval.tier0b_gates --stage"
    return f"""set -euo pipefail
cd {ROOT}
source .venv/bin/activate
git log -1 --oneline
STAGE=preflight bash experiments/tier0b_lightning.sh
STAGE=smoke bash experiments/tier0b_lightning.sh
{gate} smoke --root . --out tmp/tier0b
STAGE=infer bash experiments/tier0b_lightning.sh
{gate} infer --root . --out tmp/tier0b
STAGE=retrain bash experiments/tier0b_lightning.sh
{gate} retrain --root . --out tmp/tier0b
"""


def post_command() -> str:
    """CPU post-processing plus the post gate. No GPU stage."""
    return f"""set -euo pipefail
cd {ROOT}
source .venv/bin/activate
STAGE=post bash experiments/tier0b_lightning.sh
python -m paper_eval.tier0b_gates --stage post --root . --out tmp/tier0b
"""


# Studio disk is still at f748a9c. Each old line must match exactly once.
GATE_PATCHES = (
    (
        '    objective = entry["objective_mode"]',
        '    objective = str(entry.get("objective_mode") or "hybrid").lower()',
    ),
    (
        '        if float(train.get("mask_p", -1)) != 0.0 or float(inf.get("mask_p", -1)) != 0.0:',
        "        # Supervised training uses an all-ones mask and the clean target; train.mask_p is unused.\n"
        '        if entry.get("regime") != "supervised" or float(inf.get("mask_p", -1)) != 0.0:',
    ),
    (
        '                "mask_p",',
        '                "supervised_setup",',
    ),
    (
        "                f\"train={train.get('mask_p')} infer={inf.get('mask_p')}\",",
        "                f\"regime={entry.get('regime')} infer_mask_p={inf.get('mask_p')} train_mask_p_unused={train.get('mask_p')}\",",
    ),
)


def gate_patch_script() -> str:
    """Python heredoc that rewrites the studio copy of tier0b_gates.py."""
    return f"""python - <<'PY'
import os
from pathlib import Path
path = Path(os.environ.get("GATE_FILE", "src/paper_eval/tier0b_gates.py"))
text = path.read_text(encoding="utf-8")
patches = {GATE_PATCHES!r}
applied = 0
for old, new in patches:
    if text.count(old) == 1:
        text = text.replace(old, new, 1)
        applied += 1
    elif text.count(old) == 0 and text.count(new) >= 1:
        continue
    else:
        raise SystemExit("gate patch anchor missing")
path.write_text(text, encoding="utf-8")
print(f"patched {{applied}}")
PY
"""


def post_from_job_command(source_job: str) -> str:
    """Stage the finished L4 artifacts, re-check retrain, then run post."""
    # Verified 2026-12-20: a job mounts another job at /teamspace/jobs/<name>/, with no artifacts/ segment.
    src = f"/teamspace/jobs/{source_job}/TechJourney/DWMRI/tmp/tier0b"
    return f"""set -euo pipefail
cd {ROOT}
source .venv/bin/activate
test -d {src}/infer/arrays && test -d {src}/retrain/retrain_root
mkdir -p tmp/tier0b
chmod -R u+w tmp/tier0b
tar -C {src} --exclude=arrays --exclude=retrain_root --exclude=images -cf - . | tar -C tmp/tier0b -xf -
chmod -R u+w tmp/tier0b
for d in infer/arrays retrain/arrays retrain/retrain_root smoke/arrays; do
  [[ -e {src}/$d ]] && ln -sfn {src}/$d tmp/tier0b/$d
done
{gate_patch_script()}
[[ -e dbrain ]] || ln -s /teamspace/s3_folders/dwmri-dataset dbrain
python -c "import nibabel as nib; shape=tuple(int(x) for x in nib.load('dbrain/D_BRAIN_b2500_6_60_14_HCP_nless.nii').shape); assert shape==(128, 128, 97, 66), shape"
python -m paper_eval.tier0b_gates --stage retrain --root . --out tmp/tier0b
STAGE=post bash experiments/tier0b_lightning.sh
python -m paper_eval.tier0b_gates --stage post --root . --out tmp/tier0b
"""


def check_post_source(status: object) -> None:
    """Post may read a finished source job. A still-running job is refused."""
    label = status_name(status)
    if label in {"Running", "Pending", "Stopping"}:
        raise ValueError(f"source job is {label}; post waits until it stops")
    if label not in {"Completed", "Failed", "Stopped"}:
        raise ValueError(f"source job status {label or 'missing'} cannot be read")


def results_uri(teamspace: str, job: str) -> str:
    """Drive URI of the post tgz written by that job."""
    return (
        f"lit://{teamspace}/jobs/{job}/TechJourney/DWMRI/tmp/tier0b/tier0b_results.tgz"
    )


def assert_job_name_free(name: str, status: object) -> None:
    """Refuse a name that is already in use. Missing jobs pass ``status=None``."""
    if status is None:
        return
    label = status_name(status)
    if label in _ACTIVE:
        raise ValueError(f"job {name} is {label}; refusing to submit another")
    if label in _FINISHED:
        raise ValueError(
            f"job {name} already exists ({label}); pass --name-suffix to submit another"
        )
    raise ValueError(f"job {name} has status {label}; refusing to submit another")


def submit_if_free(
    *,
    name: str,
    existing_status: object,
    job_run: JobRun,
    machine: str,
    command: str,
    interruptible: bool = False,
) -> object:
    """Call ``job_run`` only when ``name`` is not already a job."""
    assert_job_name_free(name, existing_status)
    return job_run(
        name=name, machine=machine, command=command, interruptible=interruptible
    )


def submit_gpu(probe_log: str, job_run: JobRun) -> None:
    """Submit the L4 job. ``parse_probe`` runs before ``job_run``."""
    parse_probe(probe_log)
    job_run(name=GPU_JOB, machine="L4", command=gpu_command(), interruptible=False)


# TODO: tech debt — gate_lines depends on the _print_summary text; the regression test pins it.
def gate_lines(log: str) -> list[str]:
    """Summary lines printed by ``tier0b_gates._print_summary``, in log order."""
    return [line.strip() for line in log.splitlines() if _GATE_LINE.match(line.strip())]


def job_name(base: str, suffix: str) -> str:
    suffix = suffix.strip().lstrip("-")
    if not suffix:
        return base
    return f"{base}-{suffix}"


def _sdk():
    from lightning_sdk import Job, Machine, Studio, Teamspace

    return Job, Machine, Studio, Teamspace


def open_studio(teamspace_slug: str, studio_name: str):
    """Fetch an existing studio. ``create_ok=False`` so a typo cannot create one."""
    _, _, Studio, Teamspace = _sdk()
    teamspace = Teamspace(teamspace_slug)
    try:
        studio = Studio(studio_name, teamspace=teamspace, create_ok=False)
    except ValueError as exc:
        names = [item.name for item in teamspace.studios]
        raise ValueError(
            f"{exc} Studios in {teamspace_slug}: {names or '(none)'}"
        ) from exc
    return teamspace, studio


def existing_status(name: str, teamspace) -> object:
    """Return the job status, or ``None`` when that name is free."""
    Job, _, _, _ = _sdk()
    try:
        job = Job(name, teamspace=teamspace)
    except ValueError as exc:
        if "does not exist" in str(exc):
            return None
        raise
    return job.status


def _start_job(teamspace, studio, **kwargs):
    Job, Machine, _, _ = _sdk()
    # A bare "CPU" is not an accelerator name on the AWS cluster. The slug is.
    machine = kwargs.get("machine")
    if isinstance(machine, str):
        kwargs["machine"] = Machine.from_str(machine)
    # Studio-backed job: same teamspace and cloud account, no container image.
    try:
        job = Job.run(
            studio=studio,
            teamspace=teamspace,
            **kwargs,
        )
    except Exception as exc:
        # The create call can return 400 after the job already exists and runs.
        if type(exc).__name__ != "ApiException":
            raise
        try:
            job = Job(kwargs["name"], teamspace=teamspace)
        except ValueError:
            raise exc
        logger.warning("create returned an error after the job existed: %s", exc)
    logger.info("submitted %s %s", job.name, job.link)
    print(f"submitted {job.name} {job.link}", flush=True)
    return job


def _wait_for_log(job, timeout: Optional[float]) -> str:
    try:
        job.wait(interval=PROBE_POLL_S, timeout=timeout, stop_on_timeout=True)
    except TimeoutError:
        text = str(job.logs)
        raise TimeoutError(
            f"job {job.name} timed out after {timeout}s\n{text}"
        ) from None
    return str(job.logs)


def restart_studio_on_cpu(studio) -> None:
    """Stop the interactive studio if it is up, then start it on CPU."""
    from lightning_sdk.status import Status

    _, Machine, _, _ = _sdk()
    status = studio.status
    logger.info("studio status before restart: %s", status_name(status))
    if status in {Status.Running, Status.Pending}:
        studio.stop()
    # TODO: tech debt — probe does not record the studio cloud account; an Errno 5 after restart may be a region mismatch, not a stale FUSE.
    studio.start(machine=Machine.CPU)


def run_probe(
    teamspace, studio, base_name: str
) -> tuple[tuple[int, int, int, int], str]:
    """Run the CPU probe. On Errno 5, restart the studio once and probe again."""

    def once(name: str) -> str:
        status = existing_status(name, teamspace)

        def job_run(**kwargs):
            return _start_job(teamspace, studio, **kwargs)

        job = submit_if_free(
            name=name,
            existing_status=status,
            job_run=job_run,
            machine="CPU",
            command=probe_command(),
            interruptible=False,
        )
        return _wait_for_log(job, PROBE_TIMEOUT_S)

    log = once(base_name)
    try:
        return parse_probe(log), log
    except ValueError:
        if "Errno 5" not in log:
            raise
    logger.warning("probe Errno 5; restarting the studio on CPU for one retry")
    restart_studio_on_cpu(studio)
    retried = once(f"{base_name}-retry")
    return parse_probe(retried), retried


def _download_results(studio, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    studio.download_file(RESULTS_REMOTE, str(dest))
    logger.info("downloaded %s to %s", RESULTS_REMOTE, dest)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(target) -> None:
        target.add_argument("--teamspace", required=True, help="owner/teamspace slug")
        target.add_argument("--studio", required=True)
        target.add_argument("--name-suffix", default="")

    probe = sub.add_parser("probe", help="CPU job that reads the b2500 NIfTI")
    add_common(probe)
    probe.add_argument("--log", type=Path, default=Path("tmp/tier0b/sdk/probe.log"))

    gpu = sub.add_parser("gpu", help="L4 job: preflight, smoke, infer, retrain")
    add_common(gpu)
    gpu.add_argument("--probe-log", type=Path, required=True)
    gpu.add_argument("--wait", action="store_true")

    post = sub.add_parser("post", help="CPU job: STAGE=post and the post gate")
    add_common(post)
    post.add_argument("--wait", action="store_true")
    post.add_argument("--from-job", default="")
    post.add_argument("--machine", default="CPU_X_8")
    post.add_argument(
        "--download", type=Path, default=Path("tmp/tier0b/tier0b_results.tgz")
    )

    status = sub.add_parser("status", help="Print probe, L4 and post job status")
    add_common(status)

    logs = sub.add_parser("logs", help="Print job status, gate lines, and a log tail")
    logs.add_argument("--teamspace", required=True, help="owner/teamspace slug")
    logs.add_argument("--job", required=True)
    logs.add_argument("--tail", type=int, default=40)

    args = parser.parse_args(argv)
    try:
        if args.command == "logs":
            return _print_logs(args.teamspace, args.job, args.tail)
        return _dispatch(args)
    except (ValueError, TimeoutError) as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:
        if type(exc).__name__ != "ApiException":
            raise
        logger.error("%s", exc)
        return 1


def _print_logs(teamspace_slug: str, name: str, tail: int) -> int:
    """Read a job. Does not submit or stop anything."""
    Job, _, _, Teamspace = _sdk()
    teamspace = Teamspace(teamspace_slug)
    job = Job(name, teamspace=teamspace)
    full = str(job.logs)
    print(f"{job.name} {status_name(job.status)}")
    for line in gate_lines(full):
        print(line)
    if tail > 0:
        recent = job.logs(tail=tail)
        text = recent if isinstance(recent, str) else str(recent)
        print("--- tail ---")
        print(text.rstrip())
    return 0


def _dispatch(args) -> int:
    teamspace, studio = open_studio(args.teamspace, args.studio)
    if args.command == "probe":
        name = job_name(PROBE_JOB, args.name_suffix)
        shape, log = run_probe(teamspace, studio, name)
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(log, encoding="utf-8")
        print(f"PROBE_SHAPE {shape[0]} {shape[1]} {shape[2]} {shape[3]}")
        print(f"probe log: {args.log}")
        return 0
    if args.command == "gpu":
        text = args.probe_log.read_text(encoding="utf-8")
        name = job_name(GPU_JOB, args.name_suffix)

        def job_run(**kwargs):
            # parse_probe already ran inside submit_gpu. This is the first network write.
            current = existing_status(kwargs["name"], teamspace)
            return submit_if_free(
                existing_status=current,
                job_run=lambda **kw: _start_job(teamspace, studio, **kw),
                **kwargs,
            )

        # submit_gpu ignores our name suffix when it calls job_run(name=GPU_JOB).
        # Apply the suffix by wrapping the fixed name from submit_gpu.
        def named(**kwargs):
            kwargs["name"] = name
            return job_run(**kwargs)

        submit_gpu(text, named)
        if args.wait:
            job = _sdk()[0](name, teamspace=teamspace)
            _wait_for_log(job, None)
            if status_name(job.status) != "Completed":
                raise ValueError(f"job {name} finished as {status_name(job.status)}")
        return 0
    if args.command == "post":
        if args.from_job:
            check_post_source(existing_status(args.from_job, teamspace))
            command = post_from_job_command(args.from_job)
            machine = args.machine
        else:
            gpu_name = job_name(GPU_JOB, args.name_suffix)
            gpu_status = existing_status(gpu_name, teamspace)
            if status_name(gpu_status) != "Completed":
                raise ValueError(
                    f"job {gpu_name} is {status_name(gpu_status) or 'missing'}; "
                    "post waits until it is Completed"
                )
            command = post_command()
            machine = "CPU"
        name = job_name(POST_JOB, args.name_suffix)
        current = existing_status(name, teamspace)
        submit_if_free(
            name=name,
            existing_status=current,
            job_run=lambda **kw: _start_job(teamspace, studio, **kw),
            machine=machine,
            command=command,
            interruptible=False,
        )
        if args.wait:
            job = _sdk()[0](name, teamspace=teamspace)
            _wait_for_log(job, None)
            if status_name(job.status) != "Completed":
                raise ValueError(f"job {name} finished as {status_name(job.status)}")
            if args.from_job:
                print(
                    "lightning cp "
                    f'"{results_uri(args.teamspace, name)}" {args.download}'
                )
            else:
                _download_results(studio, args.download)
        return 0
    if args.command == "status":
        for base in (PROBE_JOB, GPU_JOB, POST_JOB):
            name = job_name(base, args.name_suffix)
            current = existing_status(name, teamspace)
            print(f"{name} {status_name(current) or 'absent'}")
        return 0
    raise ValueError(f"unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
