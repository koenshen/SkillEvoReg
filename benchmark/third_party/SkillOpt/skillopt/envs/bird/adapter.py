"""BIRD text-to-SQL environment adapter for ReflACT."""
from __future__ import annotations

from skillopt.datasets.base import BatchSpec
from skillopt.envs.base import EnvAdapter
from skillopt.envs.bird.dataloader import BirdDataLoader
from skillopt.envs.bird.evaluator import DEFAULT_TIMEOUT
from skillopt.envs.bird.rollout import run_batch

TASK_TYPES = ["simple", "moderate", "challenging"]


class BirdAdapter(EnvAdapter):
    """Single-turn text-to-SQL on BIRD, scored by execution accuracy."""

    def __init__(
        self,
        split_dir: str = "",
        data_path: str = "",
        split_mode: str = "split_dir",
        split_ratio: str = "2:1:7",
        split_seed: int = 42,
        split_output_dir: str = "",
        db_root: str = "",
        exec_timeout: int = 300,
        sql_timeout: float = DEFAULT_TIMEOUT,
        workers: int = 24,
        analyst_workers: int = 16,
        failure_only: bool = False,
        minibatch_size: int = 8,
        edit_budget: int = 4,
        seed: int = 42,
        limit: int = 0,
        max_completion_tokens: int = 16384,
    ) -> None:
        if not db_root:
            raise ValueError("BIRD env needs env.db_root (directory with <db_id>/<db_id>.sqlite)")
        self.db_root = db_root
        self.exec_timeout = int(exec_timeout)
        self.sql_timeout = float(sql_timeout)
        self.workers = workers
        self.max_completion_tokens = int(max_completion_tokens)
        self.analyst_workers = analyst_workers
        self.failure_only = failure_only
        self.minibatch_size = minibatch_size
        self.edit_budget = edit_budget
        self.dataloader = BirdDataLoader(
            split_dir=split_dir,
            data_path=data_path,
            split_mode=split_mode,
            split_ratio=split_ratio,
            split_seed=split_seed,
            split_output_dir=split_output_dir,
            seed=seed,
            limit=limit,
        )

    def setup(self, cfg: dict) -> None:
        super().setup(cfg)
        self.dataloader.setup(cfg)

    def get_dataloader(self):
        return self.dataloader

    def build_env_from_batch(self, batch: BatchSpec, **kwargs):
        return list(batch.payload or [])

    def build_train_env(self, batch_size: int, seed: int, **kwargs):
        batch = self.dataloader.build_train_batch(batch_size=batch_size, seed=seed, **kwargs)
        return self.build_env_from_batch(batch, **kwargs)

    def build_eval_env(self, env_num: int, split: str, seed: int, **kwargs):
        batch = self.dataloader.build_eval_batch(env_num=env_num, split=split, seed=seed, **kwargs)
        return self.build_env_from_batch(batch, **kwargs)

    def rollout(self, env_manager, skill_content: str, out_dir: str, **kwargs) -> list[dict]:
        """Run the SQL agent on a list of items. Resume-aware."""
        return run_batch(
            items=env_manager,
            out_root=out_dir,
            skill_content=skill_content,
            db_root=self.db_root,
            exec_timeout=self.exec_timeout,
            sql_timeout=self.sql_timeout,
            workers=self.workers,
            max_completion_tokens=self.max_completion_tokens,
            diagnostic_mode=kwargs.get("diagnostic_mode", False),
            diagnostic_instruction=kwargs.get("diagnostic_instruction", ""),
        )

    def run_ccv(self, **kwargs) -> dict:
        from skillopt.envs.bird.ccv import run_bird_ccv

        return run_bird_ccv(self, **kwargs)

    def get_verifier_contract(self) -> dict:
        from skillopt.envs.bird.ccv import VERIFIER_CONTRACT

        return dict(VERIFIER_CONTRACT)

    def get_task_types(self) -> list[str]:
        return list(TASK_TYPES)
