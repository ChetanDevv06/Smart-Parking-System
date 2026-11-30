"""
Smart Parking Telemetry Simulator - v2 (core model)
====================================================

Discrete-event simulation of N parking-slot sensors sharing one
IEEE 802.15.4 (2.4 GHz, 250 kbps) channel to a single edge gateway,
using non-beacon (unslotted) CSMA/CA.

What changed compared with v1 (smart_parking_telemetry_sim.py):

  MAC / radio model
    * Each sensor has ONE radio and a FIFO send queue, so a node can never
      transmit two frames at the same time (v1 allowed this).
    * Full transaction timing: backoff -> CCA (8 sym) -> RX/TX turnaround
      (12 sym) -> data frame -> turnaround -> ACK.  A failed frame waits
      macAckWaitDuration (54 sym) before it retries (v1 retried instantly).
    * Collisions are checked pair-wise between overlapping frames, and a new
      frame that hits another node's ACK destroys that ACK (the sender then
      retries and the gateway removes the duplicate by sequence number).
    * Optional random frame loss (interference / weak signal) -> tests the
      "connectivity conditions" asked for in the assignment brief.

  Fair baselines
    * Baseline 2 ("uncoord") now DOES carrier sensing.  The only difference
      to the proposed scheme is its small fixed backoff window and its fixed
      10 s heartbeat.  (In v1 it skipped CCA entirely, i.e. it was pure
      ALOHA, which is why it lost packets.)  The old behaviour is still
      available as scheme "aloha" for reference.
    * Periodic polling can be run at any interval (0.6 s, 2 s, 5 s, 10 s...).

  New metrics
    * Server staleness: % of slot-time the server shows the wrong state.
    * Update latency: time from a real car arrival/departure until the server
      shows it (mean and 95th percentile), and % of changes the server missed.
    * Node-failure detection: a fraction of sensors die mid-run; we measure
      how long until the server notices, plus false "dead sensor" alarms.
    * Drop causes (channel busy / retry limit / queue full), channel
      utilisation, 95th-percentile delay.

  Fair randomness
    * Vehicle arrivals and sensor failures use their own random stream, so
      every scheme sees exactly the same cars for a given seed
      ("common random numbers").  Only the MAC randomness differs.
"""

from __future__ import annotations

import bisect
import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Optional

# ---------------------------------------------------------------------------
# IEEE 802.15.4 2.4 GHz O-QPSK PHY / MAC constants
# ---------------------------------------------------------------------------
BIT_RATE = 250_000.0                 # bit/s
SYMBOL = 16e-6                       # 1 symbol = 16 us (62.5 ksymbol/s)
PAYLOAD_BYTES = 32
HEADER_BYTES = 15                    # PHY (6) + MAC header/FCS (9)
PKT_BITS = (PAYLOAD_BYTES + HEADER_BYTES) * 8   # 376 bits
ACK_BITS = 11 * 8                    # 5 B MAC ACK + 6 B PHY header
T_TX = PKT_BITS / BIT_RATE           # 1.504 ms
T_ACK = ACK_BITS / BIT_RATE          # 0.352 ms
T_TURNAROUND = 12 * SYMBOL           # aTurnaroundTime = 0.192 ms
T_CCA = 8 * SYMBOL                   # 0.128 ms
T_BACKOFF_UNIT = 20 * SYMBOL         # aUnitBackoffPeriod = 0.320 ms
T_ACK_WAIT = 54 * SYMBOL             # macAckWaitDuration = 0.864 ms
MAC_MIN_BE = 3
MAC_MAX_BE = 5
MAC_MAX_CSMA_BACKOFFS = 4
MAC_MAX_FRAME_RETRIES = 3
QUEUE_CAP = 8                        # frames waiting in a sensor's send queue


# ---------------------------------------------------------------------------
# Scheme and scenario definitions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Scheme:
    """How a sensor decides WHEN to send, and how its MAC backs off."""
    name: str
    kind: str                 # 'event_adaptive' | 'event_fixed' | 'periodic'
    interval: float = 10.0    # poll interval (periodic) or heartbeat (event_fixed)
    t_min: float = 10.0       # adaptive heartbeat lower bound
    t_max: float = 120.0      # adaptive heartbeat upper bound
    alpha: float = 2.0        # adaptive heartbeat growth factor
    backoff: str = "exponential"   # 'exponential' (standard BE 3..5) | 'fixed_small' (0..3 units)
    cca: bool = True               # False = pure ALOHA (v1 Baseline 2 behaviour)

    @property
    def label(self) -> str:
        return SCHEME_LABELS.get(self.name, self.name)


def periodic(interval: float) -> Scheme:
    tag = f"{interval:g}".replace(".", "p")
    return Scheme(name=f"periodic_{tag}", kind="periodic", interval=interval)


PROPOSED = Scheme(name="proposed", kind="event_adaptive")
UNCOORD = Scheme(name="uncoord", kind="event_fixed", interval=10.0, backoff="fixed_small", cca=True)
ALOHA = Scheme(name="aloha", kind="event_fixed", interval=10.0, backoff="fixed_small", cca=False)

SCHEME_LABELS = {
    "proposed": "Proposed (Event + Adaptive HB)",
    "uncoord": "Baseline 2 (Event + Fixed 10 s HB, small backoff)",
    "aloha": "v1 Baseline 2 (no carrier sense, ALOHA)",
}
for _iv in (0.6, 1, 2, 5, 10, 30):
    SCHEME_LABELS[periodic(_iv).name] = f"Baseline 1 (Periodic, {_iv:g} s)"


def scheme_by_name(name: str) -> Scheme:
    if name == "proposed":
        return PROPOSED
    if name == "uncoord":
        return UNCOORD
    if name == "aloha":
        return ALOHA
    if name.startswith("periodic_"):
        return periodic(float(name.split("_", 1)[1].replace("p", ".")))
    raise ValueError(f"unknown scheme '{name}'")


@dataclass(frozen=True)
class TrafficProfile:
    """Vehicle arrival/departure process per slot (each event toggles occupancy)."""
    name: str = "stress"
    base_rate: float = 0.02        # events / s / slot (v1 value: one change every 50 s)
    rush_rate: float = 0.02        # rate inside the rush window
    rush_start_frac: float = 0.0   # rush window as a fraction of T_SIM
    rush_end_frac: float = 0.0

    def rate(self, t: float, t_sim: float) -> float:
        if self.rush_start_frac * t_sim <= t < self.rush_end_frac * t_sim:
            return self.rush_rate
        return self.base_rate

    @property
    def max_rate(self) -> float:
        return max(self.base_rate, self.rush_rate)


STRESS = TrafficProfile()
# Quiet lot with a rush hour: one change per slot every ~5 min, rising to one
# every ~20 s for a 20 % window in the middle of the run (e.g. office arrival).
RUSH = TrafficProfile(name="rush", base_rate=1 / 300, rush_rate=0.05,
                      rush_start_frac=0.40, rush_end_frac=0.60)
PROFILES = {"stress": STRESS, "rush": RUSH}


@dataclass(frozen=True)
class Scenario:
    n_nodes: int
    scheme: Scheme
    seed: int
    t_sim: float = 600.0           # seconds of traffic generation
    warmup: float = 60.0           # metrics ignore packets/changes before this
    drain: float = 2.0             # extra time for in-flight frames after t_sim
    loss_prob: float = 0.0         # random frame loss (interference / weak link)
    profile: TrafficProfile = STRESS
    fail_frac: float = 0.10        # fraction of sensors that die during the run
    fail_window: tuple = (0.15, 0.45)   # failures happen uniformly in this part of T_SIM
    k_miss: float = 2.0            # server: "dead" after k x announced interval of silence
    grace: float = 1.0             # extra seconds of tolerance for MAC delay


# ---------------------------------------------------------------------------
# Internal records
# ---------------------------------------------------------------------------
@dataclass
class Frame:
    node: int
    seq: int
    gen_time: float
    state: int
    kind: str                 # 'EVENT' | 'HB' | 'POLL'
    next_interval: float      # liveness interval announced to the server
    counted: bool = True      # generated after warm-up -> included in PDR/delay
    nb: int = 0
    be: int = MAC_MIN_BE
    retries: int = 0
    # current transmission attempt
    tx_start: float = 0.0
    collided: bool = False
    ack_lost: bool = False

    @property
    def data_end(self) -> float:
        return self.tx_start + T_TX

    @property
    def ack_start(self) -> float:
        return self.data_end + T_TURNAROUND

    @property
    def ack_end(self) -> float:
        return self.ack_start + T_ACK


@dataclass
class Node:
    idx: int
    state: int = 0
    alive: bool = True
    fail_time: float = math.inf
    seq: int = 0
    queue: deque = field(default_factory=deque)
    mac_busy: bool = False
    t_hb: float = 10.0
    timer_gen: int = 0


@dataclass
class RunResult:
    n_nodes: int
    scheme: str
    seed: int
    loss_prob: float
    profile: str
    generated: int
    delivered: int
    pdr: float                    # %
    delay_mean_ms: float
    delay_p95_ms: float
    overhead_kbps: float          # data-frame bits on air (incl. retries & collisions)
    utilisation: float            # % of time the channel carries data or ACK
    drop_channel_busy: int
    drop_retry_limit: int
    drop_queue_full: int
    staleness_pct: float          # % of slot-time the server shows the wrong state
    update_lat_mean_s: float
    update_lat_p95_s: float
    missed_changes_pct: float     # changes the server never showed before the next change
    changes: int
    fail_count: int
    detect_mean_s: float          # failure detection latency (NaN if no failures)
    detect_max_s: float
    detect_censored: int          # failures not detected before the end of the run
    false_alarms_per_node_hr: float
    tx_frames_per_node_hr: float  # radio transmissions per sensor per hour (battery proxy)

    def as_dict(self) -> dict:
        return asdict(self)


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


# ---------------------------------------------------------------------------
# Vehicle / failure traces (common random numbers across schemes)
# ---------------------------------------------------------------------------
def make_traffic(sc: Scenario):
    """Return per-node vehicle event times and failure times.

    Uses its own RNG seeded only by (seed, n_nodes, profile, fail_frac) so that every
    scheme simulated with the same seed sees identical cars and failures.
    """
    rng = random.Random(f"traffic|{sc.seed}|{sc.n_nodes}|{sc.profile.name}|{sc.fail_frac}")
    events = []
    for _ in range(sc.n_nodes):
        times, t = [], 0.0
        lam_max = sc.profile.max_rate
        while True:                               # thinning for a time-varying rate
            t += rng.expovariate(lam_max)
            if t >= sc.t_sim:
                break
            if rng.random() < sc.profile.rate(t, sc.t_sim) / lam_max:
                times.append(t)
        events.append(times)
    initial = [rng.randint(0, 1) for _ in range(sc.n_nodes)]
    n_fail = int(round(sc.fail_frac * sc.n_nodes))
    fail_ids = rng.sample(range(sc.n_nodes), n_fail) if n_fail else []
    lo, hi = sc.fail_window
    fails = {i: rng.uniform(lo * sc.t_sim, hi * sc.t_sim) for i in fail_ids}
    phases = [rng.random() for _ in range(sc.n_nodes)]   # initial timer phase in [0,1)
    return events, initial, fails, phases


# ---------------------------------------------------------------------------
# The simulator
# ---------------------------------------------------------------------------
class Simulator:
    def __init__(self, sc: Scenario):
        self.sc = sc
        self.sch = sc.scheme
        self.mac_rng = random.Random(f"mac|{sc.seed}|{sc.n_nodes}|{sc.scheme.name}|{sc.loss_prob}")
        self.q = []
        self._tie = 0
        self.nodes = [Node(i) for i in range(sc.n_nodes)]
        self.active = []                       # frames whose data or ACK may still be on air

        # counters
        self.generated = 0
        self.delivered = 0
        self.delays = []
        self.tx_frames = 0
        self.busy_time = 0.0
        self.drop = {"channel_busy": 0, "retry_limit": 0, "queue_full": 0}

        # server side
        self.srv_seq = [-1] * sc.n_nodes
        self.srv_state_gen = [-math.inf] * sc.n_nodes
        self.srv_state_log = [[] for _ in range(sc.n_nodes)]   # (time, state) applied
        self.rx_log = [[] for _ in range(sc.n_nodes)]          # (time, announced interval)
        self.true_log = [[] for _ in range(sc.n_nodes)]        # (time, state)

    # -- event queue ------------------------------------------------------
    def push(self, t, etype, *payload):
        self._tie += 1
        heapq.heappush(self.q, (t, self._tie, etype, payload))

    # -- traffic sources ----------------------------------------------------
    def _schedule_timer(self, node: Node, at: float):
        node.timer_gen += 1
        if at < self.sc.t_sim:
            self.push(at, "TIMER", node.idx, node.timer_gen)

    def _enqueue(self, node: Node, now: float, kind: str, next_interval: float):
        if not node.alive:
            return
        counted = now >= self.sc.warmup
        frame = Frame(node.idx, node.seq, now, node.state, kind, next_interval, counted)
        node.seq += 1
        if counted:
            self.generated += 1
        if len(node.queue) >= QUEUE_CAP:
            if counted:
                self.drop["queue_full"] += 1
            return
        node.queue.append(frame)
        if not node.mac_busy:
            self._start_next(node, now)

    def _start_next(self, node: Node, now: float):
        if not node.queue or not node.alive:
            node.mac_busy = False
            return
        node.mac_busy = True
        frame = node.queue[0]
        frame.nb, frame.be = 0, MAC_MIN_BE
        self._backoff(frame, now)

    # -- CSMA/CA -------------------------------------------------------------
    def _backoff(self, frame: Frame, now: float):
        if self.sch.backoff == "fixed_small":
            units = self.mac_rng.randint(0, 3)
        else:
            units = self.mac_rng.randint(0, (1 << frame.be) - 1)
        self.push(now + units * T_BACKOFF_UNIT + T_CCA, "CCA_END", frame)

    def _channel_busy(self, t: float) -> bool:
        for f in self.active:
            if f.tx_start <= t < f.data_end:
                return True
            if not f.collided and f.ack_start <= t < f.ack_end:
                return True
        return False

    def _prune_active(self, now: float):
        self.active = [f for f in self.active if f.ack_end > now]

    def _tx_start(self, frame: Frame, now: float):
        self._prune_active(now)
        frame.tx_start = now
        frame.collided = False
        frame.ack_lost = False
        d0, d1 = now, now + T_TX
        for f in self.active:
            if f.tx_start < d1 and d0 < f.data_end:          # data overlaps data
                f.collided = True
                frame.collided = True
            elif not f.collided and f.ack_start < d1 and d0 < f.ack_end:   # hits an ACK
                f.ack_lost = True
                frame.collided = True
        self.active.append(frame)
        self.tx_frames += 1
        self.busy_time += T_TX
        self.push(frame.data_end, "DATA_END", frame)

    def _attempt_failed(self, frame: Frame, now: float):
        node = self.nodes[frame.node]
        frame.retries += 1
        if frame.retries > MAC_MAX_FRAME_RETRIES:
            if frame.counted:
                self.drop["retry_limit"] += 1
            self._finish(node, now)
        else:
            frame.nb, frame.be = 0, MAC_MIN_BE
            self._backoff(frame, now)

    def _finish(self, node: Node, now: float):
        if node.queue:
            node.queue.popleft()
        self._start_next(node, now)

    # -- gateway / server ------------------------------------------------------
    def _server_receive(self, frame: Frame, now: float):
        i = frame.node
        if frame.seq <= self.srv_seq[i]:
            return                                   # duplicate after a lost ACK
        self.srv_seq[i] = frame.seq
        if frame.counted:
            self.delivered += 1
            self.delays.append((now - frame.gen_time) * 1000.0)
        self.rx_log[i].append((now, frame.next_interval))
        if frame.gen_time > self.srv_state_gen[i]:
            self.srv_state_gen[i] = frame.gen_time
            self.srv_state_log[i].append((now, frame.state))

    # -- main loop -------------------------------------------------------------
    def run(self) -> RunResult:
        sc, sch = self.sc, self.sch
        events, initial, fails, phases = make_traffic(sc)

        for node in self.nodes:
            node.state = initial[node.idx]
            self.true_log[node.idx].append((0.0, node.state))
            self.srv_state_log[node.idx].append((0.0, node.state))   # server bootstrapped
            self.rx_log[node.idx].append((0.0, self._first_interval()))
            for t in events[node.idx]:
                self.push(t, "VEH", node.idx)
            if node.idx in fails:
                node.fail_time = fails[node.idx]
                self.push(node.fail_time, "FAIL", node.idx)
            node.t_hb = sch.t_min
            first = phases[node.idx] * self._first_interval()
            self._schedule_timer(node, first)

        t_end = sc.t_sim + sc.drain
        while self.q:
            now, _, etype, payload = heapq.heappop(self.q)
            if now > t_end:
                break
            if etype == "VEH":
                self._on_vehicle(self.nodes[payload[0]], now)
            elif etype == "TIMER":
                self._on_timer(self.nodes[payload[0]], payload[1], now)
            elif etype == "CCA_END":
                self._on_cca(payload[0], now)
            elif etype == "TX_START":
                frame = payload[0]
                if self.nodes[frame.node].alive:
                    self._tx_start(frame, now)
            elif etype == "DATA_END":
                self._on_data_end(payload[0], now)
            elif etype == "ACK_END":
                self._on_ack_end(payload[0], now)
            elif etype == "ACK_TIMEOUT":
                frame = payload[0]
                if self.nodes[frame.node].alive:
                    self._attempt_failed(frame, now)
            elif etype == "FAIL":
                node = self.nodes[payload[0]]
                node.alive = False
                node.queue.clear()
                node.mac_busy = False
        return self._collect()

    def _first_interval(self) -> float:
        sch = self.sch
        if sch.kind == "periodic":
            return sch.interval
        if sch.kind == "event_fixed":
            return sch.interval
        return sch.t_min

    def _on_vehicle(self, node: Node, now: float):
        if not node.alive:
            return
        node.state ^= 1
        self.true_log[node.idx].append((now, node.state))
        sch = self.sch
        if sch.kind == "periodic":
            return                                   # polling ignores the change until next poll
        if sch.kind == "event_adaptive":
            node.t_hb = sch.t_min
            self._enqueue(node, now, "EVENT", sch.t_min)
            self._schedule_timer(node, now + sch.t_min)
        else:                                        # event_fixed
            self._enqueue(node, now, "EVENT", sch.interval)
            self._schedule_timer(node, now + sch.interval)

    def _on_timer(self, node: Node, gen: int, now: float):
        if not node.alive or gen != node.timer_gen:
            return                                   # stale timer (reset by an event)
        sch = self.sch
        if sch.kind == "periodic":
            self._enqueue(node, now, "POLL", sch.interval)
            self._schedule_timer(node, now + sch.interval)
        elif sch.kind == "event_fixed":
            self._enqueue(node, now, "HB", sch.interval)
            self._schedule_timer(node, now + sch.interval)
        else:
            node.t_hb = min(sch.alpha * node.t_hb, sch.t_max)
            self._enqueue(node, now, "HB", node.t_hb)
            self._schedule_timer(node, now + node.t_hb)

    def _on_cca(self, frame: Frame, now: float):
        node = self.nodes[frame.node]
        if not node.alive:
            return
        if not self.sch.cca or not self._channel_busy(now):
            self.push(now + T_TURNAROUND, "TX_START", frame)
            return
        frame.nb += 1
        frame.be = min(frame.be + 1, MAC_MAX_BE)
        if frame.nb > MAC_MAX_CSMA_BACKOFFS:
            if frame.counted:
                self.drop["channel_busy"] += 1
            self._finish(node, now)
        else:
            self._backoff(frame, now)

    def _on_data_end(self, frame: Frame, now: float):
        node = self.nodes[frame.node]
        ok = (not frame.collided) and (self.mac_rng.random() >= self.sc.loss_prob)
        if ok:
            self._server_receive(frame, now)          # gateway has the frame now
            self.busy_time += T_ACK
            self.push(frame.ack_end, "ACK_END", frame)
        else:
            frame.collided = True                     # no ACK will be sent
            if node.alive:
                self.push(now + T_ACK_WAIT, "ACK_TIMEOUT", frame)

    def _on_ack_end(self, frame: Frame, now: float):
        node = self.nodes[frame.node]
        if not node.alive:
            return
        if frame.ack_lost:
            # gateway got the data but the sender never saw the ACK; it waits
            # for the rest of macAckWaitDuration and then retries
            self.push(frame.data_end + T_ACK_WAIT, "ACK_TIMEOUT", frame)
        else:
            self._finish(node, now)

    # -- metrics -------------------------------------------------------------------
    def _collect(self) -> RunResult:
        sc = self.sc
        w0 = sc.warmup
        stale_time = 0.0
        observed_time = 0.0
        latencies = []
        missed = 0
        changes = 0
        detect = []
        censored = 0
        false_alarms = 0
        alive_time = 0.0

        for i, node in enumerate(self.nodes):
            w1 = min(node.fail_time, sc.t_sim)
            if w1 > w0:
                st, lat, miss, ch = _staleness(self.true_log[i], self.srv_state_log[i], w0, w1)
                stale_time += st
                observed_time += w1 - w0
                latencies.extend(lat)
                missed += miss
                changes += ch

            # liveness monitoring at the server
            rx = self.rx_log[i]
            fa, det = _liveness(rx, node.fail_time, sc.t_sim + sc.drain, sc.k_miss, sc.grace, w0)
            false_alarms += fa
            alive_time += max(0.0, min(node.fail_time, sc.t_sim) - w0)
            if node.fail_time < math.inf:
                if det is None:
                    censored += 1
                else:
                    detect.append(det)

        lat_sorted = sorted(latencies)
        d_sorted = sorted(self.delays)
        dur = sc.t_sim + sc.drain
        n_alive_hours = alive_time / 3600.0
        return RunResult(
            n_nodes=sc.n_nodes, scheme=self.sch.name, seed=sc.seed,
            loss_prob=sc.loss_prob, profile=sc.profile.name,
            generated=self.generated, delivered=self.delivered,
            pdr=100.0 * self.delivered / self.generated if self.generated else 100.0,
            delay_mean_ms=sum(self.delays) / len(self.delays) if self.delays else float("nan"),
            delay_p95_ms=_percentile(d_sorted, 0.95),
            overhead_kbps=self.tx_frames * PKT_BITS / dur / 1000.0,
            utilisation=100.0 * self.busy_time / dur,
            drop_channel_busy=self.drop["channel_busy"],
            drop_retry_limit=self.drop["retry_limit"],
            drop_queue_full=self.drop["queue_full"],
            staleness_pct=100.0 * stale_time / observed_time if observed_time else 0.0,
            update_lat_mean_s=sum(lat_sorted) / len(lat_sorted) if lat_sorted else float("nan"),
            update_lat_p95_s=_percentile(lat_sorted, 0.95),
            missed_changes_pct=100.0 * missed / changes if changes else 0.0,
            changes=changes,
            fail_count=len(detect) + censored,
            detect_mean_s=sum(detect) / len(detect) if detect else float("nan"),
            detect_max_s=max(detect) if detect else float("nan"),
            detect_censored=censored,
            false_alarms_per_node_hr=false_alarms / n_alive_hours if n_alive_hours else 0.0,
            tx_frames_per_node_hr=self.tx_frames / (sc.n_nodes * dur / 3600.0),
        )


def _staleness(true_log, srv_log, w0, w1):
    """Compare the real slot state with what the server shows, inside [w0, w1).

    Returns (wrong_time, latencies, missed_changes, changes):
      wrong_time   - seconds the server showed the wrong state
      latencies    - for each real change: seconds until the server showed it
      missed       - changes overtaken by the next change before the server saw them
    """
    # merge both step functions on one time line
    pts = sorted({t for t, _ in true_log} | {t for t, _ in srv_log} | {w0, w1})
    ti = si = 0
    true_s = srv_s = None
    wrong = 0.0
    prev_t = None
    for t in pts:
        if prev_t is not None:
            a, b = max(prev_t, w0), min(t, w1)
            if b > a and true_s != srv_s:
                wrong += b - a
        while ti < len(true_log) and true_log[ti][0] <= t:
            true_s = true_log[ti][1]
            ti += 1
        while si < len(srv_log) and srv_log[si][0] <= t:
            srv_s = srv_log[si][1]
            si += 1
        prev_t = t
        if t >= w1:
            break

    # per-change update latency
    latencies, missed, changes = [], 0, 0
    srv_times = [t for t, _ in srv_log]

    for k in range(1, len(true_log)):
        tc, s = true_log[k]
        if tc < w0 or tc >= w1:
            continue
        changes += 1
        t_next = true_log[k + 1][0] if k + 1 < len(true_log) else w1
        # server state at tc
        j = bisect.bisect_right(srv_times, tc) - 1
        if srv_log[j][1] == s:
            latencies.append(0.0)
            continue
        found = None
        for t_srv, s_srv in srv_log[j + 1:]:
            if t_srv >= t_next:
                break
            if s_srv == s:
                found = t_srv
                break
        if found is None:
            missed += 1
        else:
            latencies.append(found - tc)
    return wrong, latencies, missed, changes


def _liveness(rx_log, fail_time, t_end, k_miss, grace, w0):
    """Server-side dead-sensor detector.

    The server declares a sensor dead when it has heard nothing for
    k_miss x (interval announced in the last packet) + grace seconds.

    Returns (false_alarms, detection_latency or None):
      false_alarms  - times an ALIVE sensor was wrongly declared dead (after w0)
      detection     - for a failed sensor, seconds from failure to detection
    """
    false_alarms = 0
    for (t0, iv), (t1, _) in zip(rx_log, rx_log[1:]):
        deadline = t0 + k_miss * iv + grace
        if t1 > deadline and deadline >= w0 and deadline < fail_time:
            false_alarms += 1
    if fail_time == math.inf:
        t0, iv = rx_log[-1]
        deadline = t0 + k_miss * iv + grace
        if deadline < t_end and deadline >= w0:
            false_alarms += 1
        return false_alarms, None
    # failed sensor: last packet heard before the failure
    t0, iv = rx_log[-1]
    deadline = t0 + k_miss * iv + grace
    if deadline >= t_end:
        return false_alarms, None
    return false_alarms, max(0.0, deadline - fail_time)


def simulate(sc: Scenario) -> RunResult:
    return Simulator(sc).run()
