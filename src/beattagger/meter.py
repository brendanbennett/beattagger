"""Bar tracking that allows irregular bars.

allin1's own downbeats come from madmom's DBN with a *fixed* bar length for the whole song, so an inserted
2/4 bar can't be represented: the downbeats silently drift onto beat 3 until the end. Here we re-decode bars
from the beat times + the network's downbeat activation with a Viterbi over "position in bar", allowing
(penalised) short bars of 2 or 3 beats and long bars of 5 or 6 beats.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FPS = 100


@dataclass
class Bars:
    starts: np.ndarray    # beat index where each bar starts
    lengths: np.ndarray   # beats per bar
    beat_times: np.ndarray
    downbeat_prob: np.ndarray  # per-beat downbeat activation

    def __len__(self) -> int:
        return len(self.starts)

    @property
    def times(self) -> np.ndarray:
        return self.beat_times[self.starts]

    def irregular(self) -> list[int]:
        """Indices of bars that aren't 4 beats (ignoring the first and last, which are often partial)."""
        return [i for i in range(1, len(self) - 1) if self.lengths[i] != 4]


def beat_downbeat_prob(beats: np.ndarray, act_downbeat: np.ndarray, fps: int = FPS, win: float = 0.07) -> np.ndarray:
    act = np.asarray(act_downbeat, dtype=float)
    w = int(round(win * fps))
    out = np.zeros(len(beats))
    for j, t in enumerate(beats):
        c = int(round(t * fps))
        a, b = max(0, c - w), min(len(act), c + w + 1)
        out[j] = act[a:b].max() if b > a else 0.0
    return out


def track_bars(beats: np.ndarray, act_downbeat: np.ndarray | None, *, fixed_downbeats: np.ndarray | None = None,
               short_bar_cost: float = 10.0, long_bar_cost: float = 12.0, obs_weight: float = 1.0,
               allow_irregular: bool = True) -> Bars:
    beats = np.asarray(beats, dtype=float)
    n = len(beats)
    if n == 0:
        return Bars(np.zeros(0, int), np.zeros(0, int), beats, np.zeros(0))
    if act_downbeat is None or len(act_downbeat) == 0 or not allow_irregular:
        # Fall back to the fixed-meter downbeats from allin1.
        fd = fixed_downbeats if fixed_downbeats is not None else beats[::4]
        starts = np.unique(np.searchsorted(beats, np.asarray(fd) - 1e-3))
        starts = starts[starts < n]
        if len(starts) == 0 or starts[0] != 0:
            starts = np.insert(starts, 0, 0)
        lengths = np.diff(np.append(starts, n))
        dp = beat_downbeat_prob(beats, act_downbeat) if act_downbeat is not None else np.zeros(n)
        return Bars(starts, lengths, beats, dp)

    raw = beat_downbeat_prob(beats, act_downbeat)
    # Relative evidence: on fast salsa the network is unsure (peaks of 0.1-0.3), so compare each beat with
    # the strongest beat in its neighbourhood (+-8 beats) instead of using absolute probabilities.
    local_max = np.array([raw[max(0, j - 8): j + 9].max() for j in range(n)])
    p = np.clip(0.9 * raw / (local_max + 1e-3), 1e-3, 0.95)
    L = 6  # max bar length in beats; state = beats elapsed in current bar (0 = downbeat)
    # cost of ending a bar after `k` beats (i.e. transitioning state k-1 -> 0)
    end_cost = {2: short_bar_cost, 3: short_bar_cost, 4: 0.0, 5: long_bar_cost, 6: long_bar_cost * 0.75}
    emit_db = -np.log(p) * obs_weight          # cost of being a downbeat
    emit_nd = -np.log(1 - p) * obs_weight      # cost of not being one
    INF = 1e18
    cost = np.full(L, INF)
    # Song may start mid-bar: any start state, small preference for starting on a downbeat.
    cost[:4] = [emit_db[0], emit_nd[0] + 1, emit_nd[0] + 1, emit_nd[0] + 1]
    back = np.zeros((n, L), dtype=np.int8)
    for j in range(1, n):
        new = np.full(L, INF)
        # continue the bar: state k -> k+1
        new[1:] = cost[:-1]
        back[j, 1:] = np.arange(L - 1)
        # end the bar: state k-1 -> 0 (bar of length k)
        best, arg = INF, 0
        for k, c in end_cost.items():
            if cost[k - 1] + c < best:
                best, arg = cost[k - 1] + c, k - 1
        new[0] = best
        back[j, 0] = arg
        new[0] += emit_db[j]
        new[1:] += emit_nd[j]
        cost = new
    # Song may end mid-bar: free end state.
    state = np.zeros(n, dtype=int)
    state[-1] = int(np.argmin(cost))
    for j in range(n - 1, 0, -1):
        state[j - 1] = back[j, state[j]]
    starts = np.flatnonzero(state == 0)
    if len(starts) == 0 or starts[0] != 0:
        starts = np.insert(starts, 0, 0)  # leading partial bar (pickup)
    lengths = np.diff(np.append(starts, n))
    return Bars(starts, lengths, beats, raw)
