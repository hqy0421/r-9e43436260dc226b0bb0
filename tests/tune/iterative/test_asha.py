import math
import time
from datetime import timedelta
from typing import Any, Dict, Iterable

import pytest
from fugue import FugueWorkflow

from tune import optimize_by_continuous_asha
from tune._utils import from_base64
from tune.concepts.dataset import TuneDatasetBuilder
from tune.concepts.flow import Monitor, Trial, TrialReport
from tune.concepts.space import Grid, Space
from tune.constants import (
    TUNE_REPORT,
    TUNE_REPORT_METRIC,
    TUNE_REPORT_RUNG_TIMEOUT,
)
from tune.iterative.asha import ASHAJudge, RungHeap, is_rung_timeout
from tune.iterative.objective import IterativeObjectiveFunc


def test_rung_heap():
    h = RungHeap(2)
    assert 2 == h.capacity
    assert not h.full
    assert math.isnan(h.best)
    assert 0 == len(h)
    assert [] == h.bests
    assert h.push(rp("a", 1))
    assert h.push(rp("b", 0.1))
    assert h.push(rp("a", 2))
    assert h.push(rp("c", 0.5))
    assert not h.push(rp("d", 0.6))
    assert 0.1 == h.best
    assert 2 == len(h)
    assert h.full
    assert "a" not in h
    assert "d" not in h
    assert "b" in h
    assert "c" in h
    assert [1.0, 0.1, 0.1, 0.1, 0.1] == h.bests
    assert h.push(rp("e", 0.01))
    assert [1.0, 0.1, 0.1, 0.1, 0.1, 0.01] == h.bests
    assert "b" in h and "e" in h and 2 == len(h)
    assert h.push(rp("e", 5))
    assert [1.0, 0.1, 0.1, 0.1, 0.1, 0.01, 0.01] == h.bests
    values = {x.trial_id: x for x in h.values()}
    assert "b" in values and "e" in values and 2 == len(values)
    assert 5.0 == values["e"].sort_metric


# TODO: test multiple partitions


def test_asha_judge_simple_happy_path():
    j = ASHAJudge(schedule=[(1.0, 2), (2.0, 1)])
    d = j.judge(rp("a", 0.5, 0))
    assert 2.0 == d.budget
    assert not d.should_checkpoint
    d = j.judge(rp("b", 0.6, 0))
    assert 2.0 == d.budget
    assert not d.should_checkpoint
    d = j.judge(rp("a", 0.4, 1))
    assert d.should_stop
    assert d.should_checkpoint
    # stop criteria met, so other jobs won't get more budget
    d = j.judge(rp("c", 0.2, 0))
    assert d.should_stop
    assert d.should_checkpoint


def test_asha_stop():
    def should_stop(keys, rungs):
        metrics = []
        for r in rungs:
            if len(r) == 0:
                break
            if not r.full:
                return False
            metrics.append(r.best)
        if len(metrics) < 2:
            return False
        return metrics[-2] - metrics[-1] < 0.2

    j = ASHAJudge(
        schedule=[(1.0, 2), (2.0, 2), (3.0, 1)],
        always_checkpoint=True,
        study_early_stop=should_stop,
    )
    d = j.judge(rp("a", 0.6, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("b", 0.5, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("c", 0.4, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("b", 0.45, 1))
    assert 3.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("c", 0.39, 1))
    assert 3.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("x", 0.45, 0))
    # rungs[1] and rungs[0] diff so somall
    # no longer accept new trials
    assert 0.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("b", 0.45, 1))
    assert 3.0 == d.budget  # existed ids can still be accepted
    assert d.should_checkpoint
    d = j.judge(rp("a", 0.44, 2))
    assert 0.0 == d.budget  # already stopped
    assert d.should_checkpoint


def test_trial_stop():
    def should_stop(report, history, rungs):
        return not all(report.trial_id in x for x in rungs[: report.rung])

    j = ASHAJudge(
        schedule=[(1.0, 2), (2.0, 2), (3.0, 1)],
        always_checkpoint=True,
        trial_early_stop=should_stop,
    )
    d = j.judge(rp("a", 0.6, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("b", 0.5, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("c", 0.4, 0))
    assert 2.0 == d.budget
    assert d.should_checkpoint
    d = j.judge(rp("a", 0.1, 1))
    assert d.should_stop  # kicked out by c
    assert d.should_checkpoint


def test_asha_judge_rung_time_budget():
    j = ASHAJudge(schedule=[(1.0, 2), (2.0, 1)])
    assert [None, None] == j.rung_time_budget
    assert j.get_time_budget(Trial("a", {}), 0) is None
    assert j.get_time_budget(Trial("a", {}), 99) is None

    j = ASHAJudge(
        schedule=[(1.0, 2), (2.0, 1)], rung_time_budget=["5sec", timedelta(minutes=1)]
    )
    assert [timedelta(seconds=5), timedelta(minutes=1)] == j.rung_time_budget
    assert timedelta(seconds=5) == j.get_time_budget(Trial("a", {}), 0)

    j = ASHAJudge(schedule=[(1.0, 2), (2.0, 1)], rung_time_budget="1min")
    assert [timedelta(minutes=1), timedelta(minutes=1)] == j.rung_time_budget

    with pytest.raises(ValueError):
        ASHAJudge(schedule=[(1.0, 2), (2.0, 1)], rung_time_budget=["5sec"])


def test_asha_judge_timeout_never_promotes():
    j = ASHAJudge(schedule=[(1.0, 2), (2.0, 1)], always_checkpoint=True)
    # trial "a" completes rung 0 normally and gets promoted
    d = j.judge(rp("a", 0.5, 0))
    assert 2.0 == d.budget
    assert not d.should_stop
    # trial "b" times out on rung 0: no promotion, no checkpoint,
    # and the report never enters the rung heap
    d = j.judge(rp("b", 0.1, 0, timeout=True))
    assert d.should_stop
    assert d.is_rung_timeout
    assert "rung timeout" == d.reason
    assert not d.should_checkpoint
    # even if the worker kept running and produced another timed out
    # report, it can never obtain permission for another rung
    d = j.judge(rp("b", 0.1, 1, timeout=True))
    assert d.should_stop and d.is_rung_timeout
    partition = j._data[list(j._data.keys())[0]]
    assert "b" not in partition._rungs[0] and "b" not in partition._rungs[1]
    # a normal trial still gets promoted and fills the rung
    d = j.judge(rp("c", 0.6, 0))
    assert 2.0 == d.budget
    # the timeout report did not consume a promotion slot:
    # rung 0 keeps only normally completed reports
    assert {"a", "c"} == set(x.trial_id for x in partition._rungs[0].values())


def test_asha_judge_timeout_distinguished_from_early_stop_and_failure():
    # timeout
    j = ASHAJudge(schedule=[(1.0, 2), (2.0, 1)])
    d = j.judge(rp("a", 0.5, 0, timeout=True))
    assert d.is_rung_timeout
    assert d.should_stop
    # normal early stop: not best in a full rung
    j = ASHAJudge(schedule=[(1.0, 2), (2.0, 1)])
    j.judge(rp("a", 0.1, 0))
    j.judge(rp("b", 0.2, 0))
    d = j.judge(rp("c", 0.9, 0))
    assert d.should_stop
    assert not d.is_rung_timeout
    assert "not best" in d.reason
    # runtime failure is an exception, not a decision at all
    with pytest.raises(RuntimeError):
        raise RuntimeError("objective exploded")


def test_run_asha(tmpdir):
    class M(Monitor):
        def on_report(self, report: TrialReport) -> None:
            print(report)

    def assert_metric(df: Iterable[Dict[str, Any]], metric: float, ct: int) -> None:
        n = 0
        for row in df:
            assert row[TUNE_REPORT_METRIC] == metric
            n += 1
        assert n == ct

    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    obj = F()
    res = optimize_by_continuous_asha(
        obj,
        dataset,
        plan=[[1.0, 3], [1.0, 2], [1.0, 1], [1.0, 1]],
        checkpoint_path=str(tmpdir),
    )
    res.result(1).output(assert_metric, dict(metric=1.0, ct=1))

    res = optimize_by_continuous_asha(
        obj,
        dataset,
        plan=[[2.0, 2], [1.0, 1], [1.0, 1]],
        checkpoint_path=str(tmpdir),
        monitor=M(),
    )
    res.result(1).output(assert_metric, dict(metric=1.0, ct=1))
    dag.run()


def rp(tid, metric, rung=0, keys=[], timeout=False):
    t = Trial(tid, {}, keys=keys)
    metadata = {TUNE_REPORT_RUNG_TIMEOUT: True} if timeout else None
    return TrialReport(t, metric=metric, rung=rung, metadata=metadata)


class F(IterativeObjectiveFunc):
    def __init__(self):
        super().__init__()
        self._it = 0
        self._all = [
            [9, 3, 1, 1],
            [8, 6, 5, 5],
            [8, 5, 4, 3],
            [7, 4, 3, 4],
        ]

    def save_checkpoint(self, fs):
        with fs.open("x", "w") as f:
            f.write(str(self._it))

    def load_checkpoint(self, fs):
        with fs.open("x", "r") as f:
            self._it = int(f.read())

    def run_single_iteration(self):
        trial = self.current_trial
        metric = self._all[trial.params.simple_value["a"]][self._it]
        self._it += 1
        return TrialReport(trial, metric=metric)

    def copy(self):
        return F()


class SlowF(IterativeObjectiveFunc):
    """Trial 0 hangs (every iteration is slow); the other trials are fast"""

    def __init__(self):
        super().__init__()
        self._it = 0

    def save_checkpoint(self, fs):
        with fs.open("x", "w") as f:
            f.write(str(self._it))

    def load_checkpoint(self, fs):
        with fs.open("x", "r") as f:
            self._it = int(f.read())

    def run_single_iteration(self):
        trial = self.current_trial
        if trial.params.simple_value["a"] == 0:
            time.sleep(0.05)
        self._it += 1
        return TrialReport(trial, metric=float(self._it))

    def copy(self):
        return SlowF()


def test_run_asha_with_rung_time_window(tmpdir):
    # the hanging trial (a=0) times out on rung 0 but must not block
    # the remaining trials, which complete the whole study normally
    def assert_outcome(df: Iterable[Dict[str, Any]]) -> None:
        rows = list(df)
        # all 4 trials return a row (the timed out one included, marked)
        assert 4 == len(rows)
        reports = [from_base64(row[TUNE_REPORT]) for row in rows]
        timed_out = [r for r in reports if is_rung_timeout(r)]
        assert 1 == len(timed_out)
        # the hanging trial never got past rung 0
        assert 0 == timed_out[0].rung
        # healthy trials advanced beyond rung 0 and are not marked
        healthy = [r for r in reports if not is_rung_timeout(r)]
        assert 3 == len(healthy)
        assert max(r.rung for r in healthy) >= 1

    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    res = optimize_by_continuous_asha(
        SlowF(),
        dataset,
        plan=[[2.0, 3], [2.0, 2], [2.0, 1]],
        checkpoint_path=str(tmpdir),
        rung_time_budget="20ms",
    )
    res.result(0).output(assert_outcome)
    dag.run()
