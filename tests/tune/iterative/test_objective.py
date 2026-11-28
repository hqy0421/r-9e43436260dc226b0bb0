from datetime import timedelta
from time import sleep

import pytest
from fsspec.implementations.dirfs import DirFileSystem

from tune.concepts.checkpoint import Checkpoint
from tune.concepts.flow import Monitor, Trial, TrialDecision, TrialJudge, TrialReport
from tune.constants import TUNE_REPORT_RUNG_TIMEOUT
from tune.iterative.asha import is_rung_timeout
from tune.iterative.objective import (
    IterativeObjectiveFunc,
    RungResult,
    validate_iterative_objective,
)


class F(IterativeObjectiveFunc):
    def __init__(self):
        self.v = -10
        super().__init__()

    def copy(self) -> "F":
        return F()

    def initialize(self) -> None:
        self.v = 0

    def finalize(self) -> None:
        self.v = -10

    def load_checkpoint(self, fs: DirFileSystem) -> None:
        with fs.open("x", "r") as f:
            self.v = int(f.read())

    def save_checkpoint(self, fs: DirFileSystem) -> None:
        with fs.open("x", "w") as f:
            f.write(str(self.v))

    def run_single_iteration(self) -> TrialReport:
        self.v += 1
        return TrialReport(self.current_trial, self.v, metadata={"d": 4})

    def generate_sort_metric(self, value: float) -> float:
        return -value


class J(TrialJudge):
    def __init__(self, schedule):
        super().__init__()
        self.schedule = schedule

    def can_accept(self, trial: Trial) -> bool:
        return True

    def get_budget(self, trial: Trial, rung: int) -> float:
        return float(self.schedule[rung]) if rung < len(self.schedule) else 0.0

    def judge(self, report: TrialReport) -> TrialDecision:
        self.report = report
        return TrialDecision(
            report,
            budget=0,  # stop at each rung
            should_checkpoint=True,
            metadata={"x": 1},
        )


class M(Monitor):
    def __init__(self):
        self._reports = []

    def on_report(self, report: TrialReport) -> None:
        return self._reports.append(report)


def test_objective_func(tmpdir):
    fs = DirFileSystem(str(tmpdir))
    j = J([3, 3, 2])
    f = F().copy()
    t = Trial("abc", {"a": 1})
    f.run(t, judge=j, checkpoint_basedir_fs=fs)
    assert -10 == f.v
    f.run(t, judge=j, checkpoint_basedir_fs=fs)
    assert -10 == f.v
    assert 6.0 == j.report.metric
    assert -6.0 == j.report.sort_metric
    f.run(t, judge=j, checkpoint_basedir_fs=fs)
    assert -10 == f.v
    assert 8.0 == j.report.metric
    assert -8.0 == j.report.sort_metric


def test_validator():
    m = M()
    for cont in [True, False]:
        validate_iterative_objective(
            F(),
            Trial("abc", {"a": 1}),
            [3, 3, 2],
            lambda reports: [-3.0, -6.0, -8.0] == [x.sort_metric for x in reports],
            continuous=cont,
            monitor=m,
        )
    assert 6 == len(m._reports)


class TimeWindowJudge(TrialJudge):
    """Judge giving each rung a cost budget of 10 and an optional
    wall clock window. The latest decision is retained for assertions."""

    def __init__(self, time_budget=None):
        super().__init__()
        self._time_budget = time_budget
        self.decisions = []
        self.time_queries = []
        self.report = None

    def can_accept(self, trial: Trial) -> bool:
        return True

    def get_budget(self, trial: Trial, rung: int) -> float:
        return 10.0

    def get_time_budget(self, trial: Trial, rung: int):
        self.time_queries.append(rung)
        return self._time_budget

    def judge(self, report: TrialReport) -> TrialDecision:
        self.report = report
        decision = TrialDecision(
            report,
            budget=0.0,
            should_checkpoint=not is_rung_timeout(report),
            reason=(
                TrialDecision.RUNG_TIMEOUT
                if is_rung_timeout(report)
                else "done"
            ),
        )
        self.decisions.append(decision)
        return decision


class SlowF(IterativeObjectiveFunc):
    """Each iteration sleeps for ``delay`` seconds and costs 1 unit"""

    def __init__(self, delay=0.05):
        super().__init__()
        self.delay = delay
        self.v = 0

    def copy(self) -> "SlowF":
        return SlowF(self.delay)

    def save_checkpoint(self, fs: DirFileSystem) -> None:
        with fs.open("x", "w") as f:
            f.write(str(self.v))

    def load_checkpoint(self, fs: DirFileSystem) -> None:
        with fs.open("x", "r") as f:
            self.v = int(f.read())

    def run_single_iteration(self) -> TrialReport:
        sleep(self.delay)
        self.v += 1
        return TrialReport(self.current_trial, self.v)


class FailingF(SlowF):
    def run_single_iteration(self) -> TrialReport:
        raise RuntimeError("objective exploded")


def test_run_single_rung_time_window():
    f = SlowF(delay=0.01)
    f._current_trial = Trial("abc", {})
    # no time window: cost budget controls the stop
    res = f.run_single_rung(budget=3)
    assert isinstance(res, RungResult)
    assert 3 == res.report.cost
    assert not res.timed_out
    # tight window: at least one iteration completes, then the window expires
    res = f.run_single_rung(budget=100, time_budget=timedelta(seconds=0.025))
    assert res.timed_out
    assert res.report.cost < 100
    assert res.report.cost >= 1


def test_run_rung_timeout_no_checkpoint_and_marked(tmpdir):
    fs = DirFileSystem(str(tmpdir))
    j = TimeWindowJudge(time_budget=timedelta(seconds=0.025))
    f = SlowF()
    f.run(Trial("abc", {}), judge=j, checkpoint_basedir_fs=fs)

    assert 1 == len(j.decisions)
    decision = j.decisions[0]
    assert decision.is_rung_timeout
    assert decision.should_stop
    assert not decision.should_checkpoint
    assert is_rung_timeout(j.report)
    assert j.report.metadata[TUNE_REPORT_RUNG_TIMEOUT] is True
    # the incomplete material must not have created a checkpoint
    assert 0 == len(_load_checkpoint(DirFileSystem("abc", fs=fs)))


def test_timeout_keeps_previous_confirmed_checkpoint(tmpdir):
    fs = DirFileSystem(str(tmpdir))
    # first run: no time window, completes and checkpoints
    j1 = TimeWindowJudge(time_budget=None)
    SlowF().run(Trial("abc", {}), judge=j1, checkpoint_basedir_fs=fs)
    assert 1 == len(j1.decisions) and not j1.decisions[0].is_rung_timeout

    ckpt = _load_checkpoint(DirFileSystem("abc", fs=fs))
    assert 1 == len(ckpt)
    with ckpt.latest.open("x", "r") as f:
        confirmed = int(f.read())
    assert confirmed >= 1

    # second run: always times out; the old checkpoint must stay intact
    j2 = TimeWindowJudge(time_budget=timedelta(seconds=0.001))
    SlowF().run(Trial("abc", {}), judge=j2, checkpoint_basedir_fs=fs)
    assert 1 == len(j2.decisions) and j2.decisions[0].is_rung_timeout
    ckpt = _load_checkpoint(DirFileSystem("abc", fs=fs))
    assert 1 == len(ckpt)
    with ckpt.latest.open("x", "r") as f:
        assert confirmed == int(f.read())


def test_timeout_stops_before_next_rung(tmpdir):
    fs = DirFileSystem(str(tmpdir))
    j = TimeWindowJudge(time_budget=timedelta(seconds=0.025))
    SlowF().run(Trial("abc", {}), judge=j, checkpoint_basedir_fs=fs)
    # the window is queried once and only one report reaches the judge
    assert [0] == j.time_queries
    assert 1 == len(j.decisions)


def test_timeout_after_resume_keeps_confirmed_checkpoint(tmpdir):
    fs = DirFileSystem(str(tmpdir))
    # run 1 completes rung 0 and checkpoints
    SlowF().run(
        Trial("abc", {}),
        judge=TimeWindowJudge(time_budget=None),
        checkpoint_basedir_fs=fs,
    )
    ck = _load_checkpoint(DirFileSystem("abc", fs=fs))
    assert 1 == len(ck)
    with ck.latest.open("__RUNG__", "r") as f:
        rung0 = int(f.read())
    assert 0 == rung0

    # run 2 resumes at rung 1 but immediately times out:
    # the run must end and the rung-0 checkpoint stays the latest
    j = TimeWindowJudge(time_budget=timedelta(seconds=0.001))
    SlowF().run(Trial("abc", {}), judge=j, checkpoint_basedir_fs=fs)
    assert 1 == len(j.decisions) and j.decisions[0].is_rung_timeout
    ck = _load_checkpoint(DirFileSystem("abc", fs=fs))
    assert 1 == len(ck)
    with ck.latest.open("__RUNG__", "r") as f:
        assert rung0 == int(f.read())


def test_runtime_failure_is_distinct_from_timeout(tmpdir):
    fs = DirFileSystem(str(tmpdir))
    j = TimeWindowJudge(time_budget=timedelta(seconds=10))
    with pytest.raises(RuntimeError):
        FailingF().run(Trial("abc", {}), judge=j, checkpoint_basedir_fs=fs)
    assert 0 == len(j.decisions)  # no report, no decision: it is a failure


def _load_checkpoint(fs):
    return Checkpoint(fs)
