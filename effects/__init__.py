"""Effect registry. Order here = keyboard shortcut 1..8."""
from .balloons import BalloonsEffect
from .confetti import ConfettiEffect
from .fireworks import FireworksEffect
from .hearts import HeartsEffect
from .lasers import LasersEffect
from .rain import RainEffect
from .thumbs import ThumbsDownEffect, ThumbsUpEffect

EFFECT_KEYS = [
    ("rain", RainEffect),
    ("hearts", HeartsEffect),
    ("lasers", LasersEffect),
    ("fireworks", FireworksEffect),
    ("balloons", BalloonsEffect),
    ("confetti", ConfettiEffect),
    ("thumbs_up", ThumbsUpEffect),
    ("thumbs_down", ThumbsDownEffect),
]


class EffectManager:
    # Effects that appear at the hands get one instance per person.
    PER_PERSON = ("hearts", "thumbs_up", "thumbs_down")

    def __init__(self, w, h, people=2):
        self.w = w
        self.effects = {key: cls(w, h) for key, cls in EFFECT_KEYS}     # primary instances
        self.pool = {key: [e] for key, e in self.effects.items()}
        for key, cls in EFFECT_KEYS:
            if key in self.PER_PERSON:
                self.pool[key] += [cls(w, h) for _ in range(people - 1)]
        self.order = [key for key, _ in EFFECT_KEYS]

    # Particle budget by number of heavy effects on screen. One effect keeps its full look;
    # stacked scenes are already crowded, so thinning them is barely visible but saves frames.
    BUDGET = {0: 1.0, 1: 1.0, 2: 0.75, 3: 0.6}
    LIGHT = ("thumbs_up", "thumbs_down")

    def _all(self):
        return [(k, e) for k in self.order for e in self.pool[k]]

    def _rebalance(self, extra=None):
        heavy = {e for k, e in self._all() if e.alive and e.emitting and k not in self.LIGHT}
        if extra is not None and extra[0] not in self.LIGHT:
            heavy.add(extra[1])
        d = self.BUDGET.get(len(heavy), 0.5)
        for _, e in self._all():
            e.density = d

    def _choose(self, key, anchor):
        """Which instance of `key` should (re)start for a gesture at `anchor`."""
        pool = self.pool[key]
        if anchor is None or len(pool) == 1:
            return pool[0]
        dist = lambda e: abs(e.anchor[0] - anchor[0]) + abs(e.anchor[1] - anchor[1])
        same = [e for e in pool if e.alive and dist(e) < 0.2 * self.w]
        if same:
            return min(same, key=dist)
        idle = [e for e in pool if not e.alive]
        return idle[0] if idle else min(pool, key=dist)

    def trigger(self, key, anchor=None):
        """Start an effect and return the instance, so the caller can make it follow a hand."""
        effect = self._choose(key, anchor)
        self._rebalance(extra=(key, effect))    # set before on_trigger so opening bursts obey it
        effect.trigger(anchor)
        return effect

    def trigger_index(self, i, anchor=None):
        if 0 <= i < len(self.order):
            self.trigger(self.order[i], anchor)

    def update(self, dt):
        self._rebalance()
        for _, e in self._all():
            e.update(dt)

    def active(self):
        return [e for _, e in self._all() if e.alive]
