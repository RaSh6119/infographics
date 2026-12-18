"""The visual judge: a VLM that compares rendered infographics. Used for evaluation only; it is not
part of the training reward (rewards/)."""

from .visual_judge import JudgeStats, VisualJudge, judge_from_config, parse_better, parse_score

__all__ = ["JudgeStats", "VisualJudge", "judge_from_config", "parse_better", "parse_score"]
