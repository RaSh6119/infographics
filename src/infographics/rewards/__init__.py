"""Phase 1 rewards for fine-tuning: render gate -> checklist score. The visual judge is separate
(src/infographics/judge/) and used for evaluation only.

They double as automated evaluation metrics (valid render rate, checklist satisfaction).
"""

from .checklist import ChecklistResult, score_checklist
from .page_text import PageText, TextItem, analyze_page
from .reward import InfographicReward, PageScore, RewardScorer, build_reward, load_reward_config

__all__ = [
    "ChecklistResult", "InfographicReward", "PageScore", "PageText", "RewardScorer", "TextItem",
    "analyze_page", "build_reward", "load_reward_config", "score_checklist",
]
