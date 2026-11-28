import tempfile
from datetime import timedelta
from time import monotonic
from typing import Callable, List, NamedTuple, Optional
from uuid import uuid4

import cloudpickle
import fsspec
from fsspec.implementations.dirfs import DirFileSystem

from tune.concepts.checkpoint import Checkpoint
from tune.concepts.flow import Monitor, Trial, TrialDecision, TrialJudge, TrialReport
from tune.constants import TUNE_REPORT_RUNG_TIMEOUT


class RungResult(NamedTuple):
    """The outcome of running one rung.

    :param report: the last report produced within the rung
    :param timed_out: whether the rung's wall clock completion window
      expired before the cost budget was fully consumed
    """

    report: TrialReport
    timed_out: bool = False


class IterativeObjectiveFunc:
    def __init__(self):
        self._rung = 0
        self._current_trial: Optional[Trial] = None

    def copy(self) -> "IterativeObjectiveFunc":  # pragma: no cover
        raise NotImplementedError

    @property
    def current_trial(self) -> Trial:
        assert self._current_trial is not None
        return self._current_trial

    @property
    def rung(self) -> int:
        return self._rung

    def generate_sort_metric(self, value: float) -> float:
        return value

    def load_checkpoint(self, fs: DirFileSystem) -> None:  # pragma: no cover
        return

    def save_checkpoint(self, fs: DirFileSystem) -> None:  # pragma: no cover
        return

    def initialize(self) -> None:  # pragma: no cover
        return

    def finalize(self) -> None:  # pragma: no cover
        return

    def run_single_iteration(self) -> TrialReport:  # pragma: no cover
        raise NotImplementedError

    def run_single_rung(
        self, budget: float, time_budget: Optional[timedelta] = None
    ) -> RungResult:
        """Run iterations until the cost ``budget`` is consumed or the
        wall clock ``time_budget`` expires.

        :param budget: cost budget of the rung
        :param time_budget: wall clock completion window of the rung.
          ``None`` means no time limit.
        :return: a :class:`~.RungResult` containing the last report and
          whether the rung timed out

        .. note::

            The time window is only checked between iterations, so an
            iteration that is already running will never be killed.
            A timeout can only be observed after at least one iteration
            has returned a report.
        """
        used = 0.0
        deadline = (
            None
            if time_budget is None
            else monotonic() + time_budget.total_seconds()
        )
        while True:
            current_report = self.run_single_iteration()
            used += current_report.cost
            report = current_report.with_cost(used)
            if used >= budget:
                return RungResult(report, timed_out=False)
            if deadline is not None and monotonic() >= deadline:
                return RungResult(report, timed_out=True)

    def run(
        self,
        trial: Trial,
        judge: TrialJudge,
        checkpoint_basedir_fs: DirFileSystem,
    ) -> None:
        checkpoint_basedir_fs.makedirs(trial.trial_id, exist_ok=True)
        checkpoint = Checkpoint(
            DirFileSystem(path=trial.trial_id, fs=checkpoint_basedir_fs)
        )
        if not judge.can_accept(trial):
            return
        self._current_trial = trial
        self.initialize()
        try:
            if len(checkpoint) > 0:
                with checkpoint.latest.open("__RUNG__", "r") as f:
                    self._rung = int(f.read()) + 1
                self.load_checkpoint(checkpoint.latest)
            budget = judge.get_budget(trial, self.rung)
            while budget > 0:
                time_budget = judge.get_time_budget(trial, self.rung)
                rung_report, timed_out = self.run_single_rung(
                    budget, time_budget
                )
                report = rung_report.with_rung(self.rung).with_sort_metric(
                    self.generate_sort_metric(rung_report.metric)
                )
                if timed_out:
                    # The rung is not completed, so it can never be promoted.
                    # No checkpoint is written, the previously confirmed
                    # checkpoint (if any) stays recoverable.
                    report = self._mark_timeout(report)
                decision = judge.judge(report)
                if not timed_out and decision.should_checkpoint:
                    with checkpoint.create() as fs:
                        with fs.open("__RUNG__", "w") as f:
                            f.write(str(self.rung))
                        self.save_checkpoint(fs)
                if timed_out or decision.should_stop:
                    break
                budget = decision.budget
                self._rung += 1
        finally:
            self.finalize()

    def _mark_timeout(self, report: TrialReport) -> TrialReport:
        metadata = dict(report.metadata)
        metadata[TUNE_REPORT_RUNG_TIMEOUT] = True
        return report.copy_with(metadata=metadata)


def validate_iterative_objective(
    func: IterativeObjectiveFunc,
    trial: Trial,
    budgets: List[float],
    validator: Callable[[List[TrialReport]], None],
    continuous: bool = False,
    checkpoint_path: str = "",
    monitor: Optional[Monitor] = None,
) -> None:
    path = checkpoint_path if checkpoint_path != "" else tempfile.gettempdir()
    fs, uri = fsspec.core.url_to_fs(path)
    fs.makedirs(uri, exist_ok=True)
    dfs = DirFileSystem(path=uri, fs=fs)
    uid = str(uuid4())
    dfs.makedirs(uid, exist_ok=True)
    basefs = DirFileSystem(path=uid, fs=dfs)
    j = _Validator(monitor, budgets, continuous=continuous)
    if continuous:
        f = cloudpickle.loads(cloudpickle.dumps(func)).copy()
        f.run(trial, j, checkpoint_basedir_fs=basefs)
    else:
        for _ in budgets:
            f = cloudpickle.loads(cloudpickle.dumps(func)).copy()
            f.run(trial, j, checkpoint_basedir_fs=basefs)
    validator(j.reports)


class _Validator(TrialJudge):
    def __init__(
        self, monitor: Optional[Monitor], budgets: List[float], continuous: bool
    ):
        super().__init__(monitor)
        self._budgets = budgets
        self._continuous = continuous
        self._reports: List[TrialReport] = []

    @property
    def reports(self) -> List[TrialReport]:
        return self._reports

    def can_accept(self, trial: Trial) -> bool:
        return True

    def get_budget(self, trial: Trial, rung: int) -> float:
        budget = self._budgets[rung] if rung < len(self._budgets) else 0.0
        self.monitor.on_get_budget(trial, rung, budget)
        return budget

    def judge(self, report: TrialReport) -> TrialDecision:
        self.monitor.on_report(report)
        self._reports.append(report)
        decision = TrialDecision(
            report,
            budget=self.get_budget(report.trial, report.rung + 1)
            if self._continuous
            else 0.0,
            should_checkpoint=report.rung >= len(self._budgets)
            if self._continuous
            else True,
        )
        self.monitor.on_judge(decision)
        return decision
