"""RCA pipeline package."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rca_pipeline.ranking import Candidate as Candidate
    from rca_pipeline.ranking import rank as rank
    from rca_pipeline.timeline import RankingWarning as RankingWarning
    from rca_pipeline.timeline import estimate_start as estimate_start


def __getattr__(name: str):
    if name in {"Candidate", "rank"}:
        from rca_pipeline import ranking

        return getattr(ranking, name)
    if name in {"RankingWarning", "estimate_start"}:
        from rca_pipeline import timeline

        return getattr(timeline, name)
    raise AttributeError(name)
