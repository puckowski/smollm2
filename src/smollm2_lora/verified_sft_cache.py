import hashlib
import json
import sqlite3
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from smollm2_lora.browser_reward import RewardBreakdown


class VerifiedSFTScoreCache:
	def __init__(
		self,
		path: Path,
		score: Callable[[str, str], RewardBreakdown],
		context: dict[str, object],
	) -> None:
		path.parent.mkdir(parents=True, exist_ok=True)
		self._connection = sqlite3.connect(path)
		self._connection.execute(
			"""
			CREATE TABLE IF NOT EXISTS scores (
				cache_key TEXT PRIMARY KEY,
				result_json TEXT NOT NULL
			)
			"""
		)
		self._connection.commit()
		self._score = score
		self._context = context
		self.hits = 0
		self.misses = 0

	def score(self, completion: str, prompt: str) -> RewardBreakdown:
		cache_key = hashlib.sha256(
			json.dumps(
				{
					"version": 1,
					"context": self._context,
					"completion": completion,
					"prompt": prompt,
				},
				sort_keys=True,
				ensure_ascii=False,
			).encode("utf-8")
		).hexdigest()
		row = self._connection.execute(
			"SELECT result_json FROM scores WHERE cache_key = ?",
			(cache_key,),
		).fetchone()
		if row is not None:
			values = json.loads(row[0])
			values["errors"] = tuple(values["errors"])
			self.hits += 1
			return RewardBreakdown(**values)

		result = self._score(completion, prompt)
		if not any(error.startswith("browser: hard timeout after ") for error in result.errors):
			self._connection.execute(
				"INSERT OR REPLACE INTO scores (cache_key, result_json) VALUES (?, ?)",
				(cache_key, json.dumps(asdict(result))),
			)
			self._connection.commit()
		self.misses += 1
		return result

	def close(self) -> None:
		self._connection.close()
