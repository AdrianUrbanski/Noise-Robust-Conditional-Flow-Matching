import os


def get_slurm_master_job_id() -> str | None:
    """Return the array master job ID (shared across all tasks), or the regular job ID, or None."""
    return os.getenv("SLURM_ARRAY_JOB_ID") or os.getenv("SLURM_JOB_ID") or None


def get_slurm_job_id() -> str | None:
    """Get the slurm job id from the environment variables, or None if not running on slurm.

    Returns:
        str: The job id. If the job is not running on slurm, returns None.
    """
    array_job_id = os.getenv("SLURM_ARRAY_JOB_ID")
    if array_job_id is not None:
        array_task_id = os.environ["SLURM_ARRAY_TASK_ID"]
        return f"{array_job_id}_{array_task_id}"
    slurm_job_id = os.getenv("SLURM_JOB_ID")
    if slurm_job_id is not None:
        return slurm_job_id
    return None
