"""Scope upstream reward side effects, not only returned batch values."""

from contextlib import contextmanager


class ScopedRewardAdapter:
    def __init__(self, manager):
        self.manager = manager
        original_call = manager.call_func_parser

        def call_func_parser(condition, env_idx):
            from utils.transformer import safe_deepcopy_keep_callable

            return original_call(safe_deepcopy_keep_callable(condition), env_idx)

        manager.call_func_parser = call_func_parser

    @contextmanager
    def scope(self, indices):
        active = frozenset(indices)
        parser = self.manager.func_parser
        original_check = parser._check_env_success
        old_cache = self.manager._gated_score_lst
        parser._check_env_success = lambda i: i in active and original_check(i)
        try:
            yield
        finally:
            parser._check_env_success = original_check
            cache = self.manager._gated_score_lst
            if cache is not None:
                self.manager._gated_score_lst = [
                    value if i in active else (old_cache[i] if old_cache is not None else 0.0)
                    for i, value in enumerate(cache)
                ]

    def evaluate(self, indices, *, final_check=True):
        with self.scope(indices):
            rewards = self.manager.get_reward(final_check=final_check)
            scores = self.manager.get_score(reward_lst=rewards)
        return rewards, scores
