"""Hold-to-trigger state machine with cooldown, tracking several people at once.

- Each gesture in view is a "track" (matched frame to frame by effect + position).
- It must be held for `hold` seconds (one-hand gestures: `hold_single`, a little longer,
  so raising the second hand for a two-hand gesture doesn't fire the one-hand effect first).
- Short detection dropouts (< `grace`) don't reset the hold.
- After firing, a track is latched: holding it longer does nothing until it is released.
- Cooldown: full-screen effects share one per effect; effects that appear at the hands
  (`LOCAL`) have one per person, so two people can each get their own heart / thumb.
"""
import math

LOCAL = ("hearts", "thumbs_up", "thumbs_down")


class Track:
    def __init__(self, gesture):
        self.gesture = gesture
        self.key = gesture.key
        self.held = 0.0
        self.lost = 0.0
        self.latched = False
        self.effect = None          # set by the caller after firing, to follow the hand


class GestureTrigger:
    def __init__(self, hold=0.5, hold_single=0.75, cooldown=2.5, grace=0.2, reach=250.0):
        self.hold = hold
        self.hold_single = hold_single
        self.cooldown = cooldown
        self.grace = grace
        self.reach = reach          # px a gesture may move between updates and stay the same one
        self.tracks = []
        self.fired = []             # (key, pos, time)

    def _cooling(self, track, now):
        local = track.key in LOCAL
        return any(k == track.key and now - t < self.cooldown
                   and (not local or math.dist(pos, track.gesture.pos) < self.reach)
                   for k, pos, t in self.fired)

    def update(self, gestures, dt, now):
        """Feed this frame's gestures. Returns (fired tracks, tracks seen this frame)."""
        free = list(self.tracks)
        seen, fired = [], []
        for g in gestures:
            near = [t for t in free if t.key == g.key and math.dist(t.gesture.pos, g.pos) < self.reach]
            if near:
                track = min(near, key=lambda t: math.dist(t.gesture.pos, g.pos))
                free.remove(track)
                track.gesture = g
                track.held += dt
                track.lost = 0.0
            else:
                track = Track(g)
                self.tracks.append(track)
            seen.append(track)

        for track in free:                  # not visible this frame: keep briefly, don't advance
            track.lost += dt
            if track.lost >= self.grace:
                self.tracks.remove(track)

        self.fired = [f for f in self.fired if now - f[2] < self.cooldown]
        for track in seen:
            need = self.hold_single if track.gesture.single else self.hold
            if not track.latched and track.held >= need and not self._cooling(track, now):
                track.latched = True
                self.fired.append((track.key, track.gesture.pos, now))
                fired.append(track)
        return fired, seen

    def progress(self, now):
        """[(key, 0..1, pos)] for gestures being held toward firing."""
        out = []
        for t in self.tracks:
            if t.latched or self._cooling(t, now):
                continue
            need = self.hold_single if t.gesture.single else self.hold
            out.append((t.key, min(1.0, t.held / need), t.gesture.pos))
        return out
