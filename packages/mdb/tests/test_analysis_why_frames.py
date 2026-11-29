"""why v2 frame logic: influence-set choice, remainder, channel typing, conversion and truth scoring."""
from __future__ import annotations

import numpy as np

from mdb.analysis.numerics.why_frames import (
    ADDR,
    DATA,
    MIXED,
    Edge,
    Frame,
    Truth,
    channel,
    choose_set,
    med_ratio,
    render,
    score,
    to_walk,
)


def test_choose_set_chain_when_one_parent_explains():
    n, rem, mode = choose_set([.9, .3], [.92, 1.0], 1.0, tau=.1, eps=.2)
    assert (n, mode) == (1, "chain") and abs(rem - .08) < 1e-9


def test_choose_set_set_when_spread():
    n, rem, mode = choose_set([.4, .35, .2, .05], [.4, .7, .85, .95], 1.0, tau=.1, eps=.2)
    assert (n, mode) == (3, "set") and abs(rem - .15) < 1e-9


def test_choose_set_never_adds_below_tau_and_reports_remainder():
    n, rem, mode = choose_set([.4, .3, .05], [.4, .6, .99], 1.0, tau=.1, eps=.1)
    assert (n, mode) == (2, "set") and abs(rem - .4) < 1e-9


def test_choose_set_stall_and_chain_only():
    assert choose_set([.05, .02], [.05, .07], 1.0, tau=.1, eps=.2) == (0, 1.0, "stall")
    n, rem, mode = choose_set([.5, .4], [.5, .95], 1.0, tau=.1, eps=.2, chain_only=True)
    assert (n, mode) == (1, "chain") and abs(rem - .5) < 1e-9


def test_choose_set_relative_to_own():
    # own .5: one parent at .45 explains .9 of the child's own effect
    n, rem, mode = choose_set([.45, .1], [.45, .5], .5, tau=.1, eps=.2)
    assert (n, mode) == (1, "chain") and abs(rem - .1) < 1e-9


def test_channel_and_med_ratio():
    assert channel(1.0, .98) == DATA and channel(1.0, .1) == ADDR and channel(1.0, .5) == MIXED
    assert channel(0.0, 0.0) == MIXED
    x = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    D = np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
    r = med_ratio(x, D)
    assert r[0] == 1.0 and np.isnan(r[1])


def _frames():
    f1 = Frame(1, 6, [5], [], {}, {}, 0.0)
    f2 = Frame(2, 5, [5, 4], [Edge((5, 5), (5, 6), .6), Edge((4, 5), (5, 6), .3, DATA)], {5: .05}, {5: "set"}, .05)
    f3 = Frame(3, 4, [4], [Edge((4, 4), (5, 5), .5, DATA), Edge((4, 4), (4, 5), .3)], {5: .1, 4: .0},
               {5: "chain", 4: "chain"}, .1)
    f4 = Frame(4, 3, [4, 3], [Edge((4, 3), (4, 4), .7), Edge((3, 3), (4, 4), .2, ADDR)], {4: .1}, {4: "set"}, .1)
    return [f1, f2, f3, f4]


def test_to_walk_and_score_read_site():
    w = to_walk(_frames())
    assert (4, 3) in w.visited and (5, 6) in w.visited and w.frames == 4
    t = Truth(bridge=4, read_levels=(4, 5), site=((4, 3),), wrong_levels=(0, 1))
    s = score(w, t, 5)
    assert s["reach"] and s["channel_ok"] and s["site_ok"] and s["dominant_read_level"] == 4
    assert s["wrong_level"] is False and s["dominant_ok"]
    s2 = score(w, Truth(bridge=4, read_levels=(2,), site=((4, 1),)), 5)
    assert not s2["reach"] and not s2["read_ok"] and not s2["site_ok"]


def test_score_control_and_address():
    w = to_walk(_frames())
    assert score(w, Truth(bridge=4, control=True), 5)["false_reach"] is True
    assert score(w, Truth(bridge=2, control=True), 5)["false_reach"] is False
    fa = [Frame(1, 4, [20]), Frame(2, 3, [20], [Edge((20, 3), (20, 4), .9, ADDR)], {20: .1}, {20: "chain"}, .1)]
    s = score(to_walk(fa), Truth(own_row=20, own_levels=(2, 3), channel=ADDR), 20)
    assert s["reach"] and s["channel_ok"]
    s = score(to_walk(fa), Truth(own_row=20, own_levels=(2,), channel=ADDR), 20)
    assert not s["reach"]


def test_render_mentions_reads():
    txt = render(_frames(), 5)
    assert "READ" in txt and txt.startswith("#0 M@t5") and "h3" in txt
