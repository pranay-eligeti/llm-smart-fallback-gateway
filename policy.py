"""Per-team limits and per-provider health (circuit breaker). In-memory, one process."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class TeamPolicy:
    rpm: int = 30
    token_budget: int = 10_000
    cost_budget_usd: float | None = None
    budget_window_s: float | None = None  # None: budget lasts for the process lifetime


class Ledger:
    """Sliding one-minute request limit plus token and estimated-cost budgets."""

    def __init__(self, default: TeamPolicy, teams: dict[str, TeamPolicy] | None = None,
                 clock=time.monotonic):
        self.default, self.teams, self.clock = default, dict(teams or {}), clock
        self.lock = threading.Lock()
        self.state = {}

    def policy(self, team) -> TeamPolicy:
        return self.teams.get(team, self.default)

    def _state(self, team):
        now = self.clock()
        policy = self.policy(team)
        state = self.state.setdefault(team, {"times": [], "tokens": 0, "cost": 0.0, "held": 0.0,
                                             "since": now})
        if policy.budget_window_s and now - state["since"] >= policy.budget_window_s:
            state.update(tokens=0, cost=0.0, since=now)
        state["times"] = [t for t in state["times"] if now - t < 60]
        return state, policy, now

    def admit(self, team, reservation: int,
              cost_hold: float = 0.0) -> tuple[str | None, int | None]:
        """Reserve capacity. Returns (denial reason, retry-after seconds) or (None, None)."""
        with self.lock:
            state, policy, now = self._state(team)
            window_left = (max(1, int(policy.budget_window_s - (now - state["since"])) + 1)
                           if policy.budget_window_s else None)
            if len(state["times"]) >= policy.rpm:
                retry = (max(1, int(60 - (now - state["times"][0])) + 1)
                         if state["times"] else None)  # rpm 0 blocks the team
                return "team request rate limit exceeded", retry
            if state["tokens"] + reservation > policy.token_budget:
                return "team token budget exceeded", window_left
            if (policy.cost_budget_usd is not None
                    and state["cost"] + state["held"] >= policy.cost_budget_usd):
                return "team cost budget exceeded", window_left
            state["times"].append(now)
            state["tokens"] += reservation
            state["held"] += cost_hold
            return None, None

    def settle(self, team, reservation: int, charged_tokens: int, cost_usd: float | None,
               cost_hold: float = 0.0):
        with self.lock:
            state, _, _ = self._state(team)
            state["tokens"] = max(0, state["tokens"] + charged_tokens - reservation)
            state["cost"] += cost_usd or 0.0
            state["held"] = max(0.0, state["held"] - cost_hold)

    def usage(self, team) -> dict:
        with self.lock:
            state, policy, _ = self._state(team)
            return {"team": team, "requests_last_minute": len(state["times"]), "rpm": policy.rpm,
                    "tokens_used": state["tokens"], "token_budget": policy.token_budget,
                    "estimated_cost_usd": round(state["cost"], 8),
                    "cost_budget_usd": policy.cost_budget_usd,
                    "budget_window_s": policy.budget_window_s}


class Breaker:
    """closed -> open after N consecutive failures -> half_open after a cooldown."""

    def __init__(self, names, threshold=3, cooldown_s=30.0, clock=time.monotonic):
        self.threshold, self.cooldown_s, self.clock = threshold, cooldown_s, clock
        self.lock = threading.Lock()
        # Traffic and probe failures are counted separately, so a passing liveness
        # probe cannot hide a backend that answers /health but fails inference.
        self.entries = {n: {"state": "closed", "failures": 0, "probe_failures": 0, "opened_at": None,
                            "last_probe": None, "last_error": None} for n in names}

    def allow(self, name) -> bool:
        with self.lock:
            e = self.entries[name]
            if e["state"] == "open" and self.clock() - e["opened_at"] >= self.cooldown_s:
                e["state"] = "half_open"
            return e["state"] != "open"

    def is_open(self, name) -> bool:
        with self.lock:
            return self.entries[name]["state"] == "open"

    def success(self, name):
        with self.lock:
            self.entries[name].update(state="closed", failures=0, probe_failures=0,
                                      opened_at=None, last_error=None)

    def failure(self, name, error_type, counter="failures"):
        with self.lock:
            e = self.entries[name]
            e[counter] += 1
            e["last_error"] = error_type
            if e["state"] == "half_open" or e[counter] >= self.threshold:
                e.update(state="open", opened_at=self.clock())

    def probe_result(self, name, ok, detail):
        """A passing probe only earns a trial request; real traffic closes the circuit."""
        if not ok:
            self.failure(name, "probe_" + detail, "probe_failures")
        with self.lock:
            e = self.entries[name]
            e["last_probe"] = detail
            if ok:
                e["probe_failures"] = 0
                if e["state"] == "open":
                    e["state"] = "half_open"

    def snapshot(self) -> dict:
        with self.lock:
            return {n: {k: v for k, v in e.items() if k != "opened_at"}
                    for n, e in self.entries.items()}
