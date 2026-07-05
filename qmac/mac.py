"""MAC layer agents.

Two implementations behind the same tiny interface:

  decide(sensed, has_packet) -> True if the node transmits this slot
  feedback(outcome)          -> called after the slot resolves

QMacAgent is the interesting one. Each drone runs its own independent
Q-table (no parameter sharing, no central critic), so the whole thing stays
decentralised. The state is deliberately small -- what did I sense, how did
my last attempt go, how full is my queue -- because a drone can observe all
of that locally without any signalling overhead.
"""

import numpy as np

# channel sensing outcomes
IDLE, BUSY = 0, 1
# transmission outcomes fed back by the simulator
OUT_SUCCESS, OUT_COLLISION, OUT_DEFER, OUT_NOTHING = 0, 1, 2, 3

# actions
A_TX, A_WAIT_SHORT, A_WAIT_LONG = 0, 1, 2
ACTION_NAMES = ["transmit", "backoff short", "backoff long"]
SHORT_WAIT = (1, 4)
LONG_WAIT = (5, 16)


class QMacAgent:
    """Independent Q-learner deciding when to seize the channel."""

    # state = (sensed channel, last outcome, queue pressure bucket)
    N_STATES = 2 * 4 * 3
    N_ACTIONS = 3

    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self.q = np.zeros((self.N_STATES, self.N_ACTIONS))
        self.eps = cfg.eps_start
        self.backoff = 0
        self.last_outcome = OUT_NOTHING
        self._pending = None  # (state, action) waiting for reward
        self.reward_log = []

    @staticmethod
    def _state_id(sensed, last_outcome, qlen, qlim):
        pressure = 0 if qlen == 0 else (1 if qlen <= qlim // 3 else 2)
        return (sensed * 4 + last_outcome) * 3 + pressure

    def decide(self, sensed, queue_len):
        if queue_len == 0:
            self._pending = None
            return False

        if self.backoff > 0:
            self.backoff -= 1
            return False

        s = self._state_id(sensed, self.last_outcome, queue_len, self.cfg.queue_limit)

        if self.rng.random() < self.eps:
            a = self.rng.integers(self.N_ACTIONS)
        else:
            a = int(np.argmax(self.q[s]))
        self.eps = max(self.cfg.eps_min, self.eps * self.cfg.eps_decay)

        self._pending = (s, a, sensed, queue_len)

        if a == A_TX:
            return True
        lo, hi = SHORT_WAIT if a == A_WAIT_SHORT else LONG_WAIT
        self.backoff = int(self.rng.integers(lo, hi + 1))
        return False

    def feedback(self, outcome, sensed_next, queue_len):
        if self._pending is None:
            return
        s, a, sensed, qlen = self._pending

        # Reward shaping. The asymmetry matters: a collision wastes the slot
        # for everyone in range, so it is punished harder than the small tax
        # for sitting on a full queue.
        if outcome == OUT_SUCCESS:
            r = 1.0
        elif outcome == OUT_COLLISION:
            r = -1.0
        else:  # deferred
            r = -0.05 if sensed == BUSY else -0.15  # waiting on an idle channel is worse
            if qlen >= self.cfg.queue_limit - 2:
                r -= 0.2  # queue about to overflow, stop being polite

        s2 = self._state_id(sensed_next, outcome, queue_len, self.cfg.queue_limit)
        best_next = self.q[s2].max()
        self.q[s, a] += self.cfg.lr * (r + self.cfg.gamma * best_next - self.q[s, a])

        self.last_outcome = outcome
        self.reward_log.append(r)
        self._pending = None


class CsmaCaAgent:
    """Textbook CSMA/CA with binary exponential backoff. The victim."""

    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self.cw = cfg.cw_min
        self.backoff = 0
        self._armed = False

    def decide(self, sensed, queue_len):
        if queue_len == 0:
            self._armed = False
            return False

        if not self._armed:
            self.backoff = int(self.rng.integers(0, self.cw))
            self._armed = True

        if sensed == BUSY:
            return False          # freeze the counter, classic 802.11 behaviour
        if self.backoff > 0:
            self.backoff -= 1
            return False
        return True

    def feedback(self, outcome, sensed_next, queue_len):
        if outcome == OUT_SUCCESS:
            self.cw = self.cfg.cw_min
            self._armed = False
        elif outcome == OUT_COLLISION:
            self.cw = min(self.cw * 2, self.cfg.cw_max)
            self._armed = False
