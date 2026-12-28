"""Labels given with the model's answer in view, and leaving them out of fits.

A ``human`` review item is decided from scratch, and its answer becomes a calibration
label. When the reviewer asked to see the model's answer first (``answer_exposure`` is
``revealed``), the label is *assisted*: people shown a suggestion tend to agree with it,
so assisted labels make the model look more often right than it is. Calibrators fitted on
them come out overconfident, and thresholds selected on them automate more than the error
budget allows.

A routing policy's ``revealed_labels: exclude`` leaves those labels out of everything that
learns from labels on the policy's behalf: threshold selection, the worker's refits, and
the drift monitor's label checks and re-selection. Every other label stays: reviews where
the answer was ``withheld`` (the API never sent it) or ``sent`` (nobody asked to see it),
``verify`` confirmations, and outcomes recorded from business events or Kafka. The cost is
fewer labels, so the gate needs more blind reviews before it automates.

The decision itself is not unlabeled: its outcome stays recorded and counted in reports.
``GET /v1/calibration/metrics?group_by=exposure`` (``dgate calibration report --by
exposure``) shows whether assisted labels look different from the rest.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from decision_gate.db.repository import LabeledRow

RevealedLabels = Literal["use", "exclude"]
"""What a policy does with labels from reviewers who revealed the model's answer."""

REVEALED = "revealed"


def without_revealed(rows: Sequence[LabeledRow]) -> tuple[list[LabeledRow], int]:
    """``(rows without assisted labels, how many were left out)``, order kept."""
    kept = [row for row in rows if row.answer_exposure != REVEALED]
    return kept, len(rows) - len(kept)


def keep_labels(
    rows: Sequence[LabeledRow], *, exclude_revealed: bool
) -> tuple[list[LabeledRow], int]:
    """The rows a fit or selection reads, and how many assisted labels it left out."""
    if not exclude_revealed:
        return list(rows), 0
    return without_revealed(rows)


__all__ = ["REVEALED", "RevealedLabels", "keep_labels", "without_revealed"]
