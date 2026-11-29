"""Sanity tests for the v2 simulator.  Run with:  python -m pytest v2/tests -q"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sim_core_v2 import (PROPOSED, UNCOORD, ALOHA, Scenario, TrafficProfile, periodic,
                         simulate, make_traffic, _staleness, _liveness, T_TX)

QUIET = TrafficProfile(name="quiet", base_rate=1e-9, rush_rate=1e-9)


def test_same_seed_same_result():
    a = simulate(Scenario(60, PROPOSED, seed=7, t_sim=200, warmup=20))
    b = simulate(Scenario(60, PROPOSED, seed=7, t_sim=200, warmup=20))
    assert a == b


def test_all_schemes_see_the_same_cars():
    s1 = Scenario(50, PROPOSED, seed=3, t_sim=200)
    s2 = Scenario(50, periodic(2.0), seed=3, t_sim=200)
    assert make_traffic(s1) == make_traffic(s2)


def test_single_node_perfect_link_delivers_everything():
    for sch in (PROPOSED, UNCOORD, periodic(1.0)):
        r = simulate(Scenario(1, sch, seed=1, t_sim=300, warmup=10, fail_frac=0))
        assert r.pdr == 100.0
        assert r.drop_channel_busy == r.drop_retry_limit == r.drop_queue_full == 0
        # delay = backoff (<= 7 units) + CCA + turnaround + frame time
        assert T_TX * 1000 < r.delay_mean_ms < 5.0


def test_total_loss_delivers_nothing():
    r = simulate(Scenario(5, PROPOSED, seed=1, t_sim=100, warmup=0, loss_prob=1.0, fail_frac=0))
    assert r.delivered == 0 and r.pdr == 0.0


def test_adaptive_heartbeat_backs_off_to_t_max():
    # no cars at all: heartbeats at 20, 40, 80, then every 120 s
    r = simulate(Scenario(1, PROPOSED, seed=1, t_sim=1000, warmup=0, fail_frac=0, profile=QUIET))
    # roughly: up to ~1 + 1 + 1 + 1 + (1000 - 160)/120 frames
    assert 8 <= r.generated <= 12


def test_periodic_frame_count():
    r = simulate(Scenario(10, periodic(2.0), seed=1, t_sim=200, warmup=0, fail_frac=0))
    assert abs(r.generated - 10 * 200 / 2.0) <= 10


def test_failures_are_detected():
    r = simulate(Scenario(20, periodic(1.0), seed=2, t_sim=300, warmup=10, fail_frac=0.25))
    assert r.fail_count == 5 and r.detect_censored == 0
    assert 0 < r.detect_mean_s <= 2 * 1.0 + 1.0 + 1e-6


def test_carrier_sense_helps():
    with_cca = simulate(Scenario(240, UNCOORD, seed=4, t_sim=200, warmup=20))
    no_cca = simulate(Scenario(240, ALOHA, seed=4, t_sim=200, warmup=20))
    assert with_cca.pdr > no_cca.pdr


def test_staleness_helper():
    true_log = [(0.0, 0), (10.0, 1), (20.0, 0)]
    srv_log = [(0.0, 0), (12.0, 1), (25.0, 0)]
    wrong, lat, missed, ch = _staleness(true_log, srv_log, 0.0, 30.0)
    assert math.isclose(wrong, 2.0 + 5.0)
    assert ch == 2 and missed == 0
    assert sorted(lat) == [2.0, 5.0]


def test_liveness_helper():
    rx = [(0.0, 10.0), (10.0, 10.0), (20.0, 10.0)]
    fa, det = _liveness(rx, fail_time=25.0, t_end=100.0, k_miss=2, grace=1.0, w0=0.0)
    assert fa == 0
    assert math.isclose(det, 20 + 21 - 25)
