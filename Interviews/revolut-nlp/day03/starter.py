"""Day 03 — data quality + votes / consensus / leave-one-out (stubs only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

# One row = one vote from one assessor on one job. Hand-checkable on purpose.
VOTES = pd.DataFrame(
    {
        "job_id": ["j1", "j1", "j1", "j2", "j2", "j3", "j4", "j4", "j4", "j4", "j5", "j5", "j5", "j6", "j6"],
        "assessor_id": ["a", "b", "c", "a", "d", "b", "a", "b", "c", "d", "c", "d", "a", "b", "e"],
        "label": [
            "good", "good", "bad",
            "bad", "bad",
            "good",
            "good", "bad", "good", "bad",
            "good", "good", None,
            "bad", "good",
        ],
    }
)


def clean_votes(votes: pd.DataFrame) -> pd.DataFrame:
    """Drop votes without a label; check one vote per (job_id, assessor_id)."""
    raise NotImplementedError


def votes_per_job_and_assessor(votes: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Task 1: number of votes per job, number of distinct jobs per assessor."""
    raise NotImplementedError


def majority_per_job(votes: pd.DataFrame) -> pd.DataFrame:
    """Task 2: n_votes and majority label per job (NaN on a tie)."""
    raise NotImplementedError


def loo_consensus(votes: pd.DataFrame) -> pd.DataFrame:
    """Task 3a: per vote, the majority label of the OTHER votes on the same job.

    Undefined (NaN) when nobody else voted or the others are tied.
    """
    raise NotImplementedError


def assessor_agreement(votes: pd.DataFrame, min_scored: int = 2) -> pd.DataFrame:
    """Task 3b + 4: per assessor n_scored, agreement, reliable flag."""
    raise NotImplementedError


if __name__ == "__main__":
    print(VOTES)
    # Say the grain first. Then check one job by hand before trusting the function.
