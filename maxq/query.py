"""Composable run predicates. A step clause binds all of its terms to one step."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .errors import InvalidInputError
from .types import StepRole, format_run_id


@dataclass(frozen=True)
class Expression:
    wire: dict

    def __and__(self, other):
        return Expression({"all": [self.wire, other.wire]})

    def __or__(self, other):
        return Expression({"any": [self.wire, other.wire]})

    def __invert__(self):
        return Expression({"not": self.wire})

    def __bool__(self):
        raise TypeError("Use &, | and ~ with parenthesized comparisons, not and, or or not")

    def then(self, other, *, within):
        """A strictly later matching step, at most `within` step positions away.

        Chain another then() to extend the sequence. Each bound counts from the step matched by the previous term.
        """
        chained = "within" in self.wire
        if not isinstance(other, Expression) or not (chained or "step" in self.wire) or "step" not in other.wire:
            raise InvalidInputError("Use step(...).then(step(...), within=k), then .then(step(...), within=k)")
        first = self.wire if chained else self.wire["step"]
        return Expression({"within": [first, other.wire["step"], within]})


class Field:
    def __init__(self, name):
        self.name = name

    def _test(self, op, value):
        if self.name == "role":
            value = StepRole.from_wire(value)
        if self.name in ("id", "parent"):
            value = format_run_id(value)
        return Expression({"field": [self.name, op, value]})

    def __eq__(self, x):
        return self._test("eq", x)

    def is_in(self, values: Iterable) -> Expression:
        """Match any of the scalar values. An empty iterable matches no rows."""
        if isinstance(values, (str, bytes, bytearray, memoryview)) or not isinstance(values, Iterable):
            raise InvalidInputError("Pass an iterable of scalar values")
        return Expression({"any": [self._test("eq", value).wire for value in values]})

    def __ne__(self, x):
        return self._test("ne", x)

    def __gt__(self, x):
        return self._test("gt", x)

    def __ge__(self, x):
        return self._test("ge", x)

    def __lt__(self, x):
        return self._test("lt", x)

    def __le__(self, x):
        return self._test("le", x)


def field(name):
    """A scalar run field, or a step field inside step()."""
    return Field(name)


def cohort(by: str, *, where: Expression, every: Expression, min_runs: int = 1) -> Expression:
    """Keep runs whose key has at least min_runs peers matching where, all of which satisfy every.

    Peers include the candidate itself if it matches where. Missing keys never form a group.
    Both peer predicates see the same collection as the outer query, before ordering and limits.
    """
    if not isinstance(by, str) or not by or by == "id" or by.startswith("step."):
        raise InvalidInputError("Group by a scalar run column other than id")
    if type(min_runs) is not int or not 1 <= min_runs < 2**32:
        raise InvalidInputError("min_runs must be a positive 32-bit integer")
    if not isinstance(where, Expression) or not isinstance(every, Expression):
        raise InvalidInputError("Pass run predicates for where and every")
    return Expression({"cohort": {"by": by, "where": where.wire, "every": every.wire, "min_runs": min_runs}})


def step(*predicates, text=None, **equals):
    """A run with one step satisfying every predicate and optional literal phrase."""
    terms = [p.wire for p in predicates]
    terms.extend((field(k) == v).wire for k, v in equals.items())
    if text is not None:
        terms.append({"text": text})
    return Expression({"step": {"all": terms}})


def text(phrase, **scope):
    """Case-sensitive contiguous text within one message fragment or decoded step."""
    return step(text=phrase, **scope)


class Selection(Sequence):
    """Ordered run IDs. Pass directly to s3_rebuild_many or export_training_batch."""

    def __init__(self, response):
        self.report = response
        self.run_ids = response["run_ids"]
        self.total = response["count"]
        self.groups = response["groups"]
        self.context = response["context"]
        self.scores = response["scores"]
        self.divergence = response["divergence"]

    def __len__(self):
        return len(self.run_ids)

    def __getitem__(self, index):
        return self.run_ids[index]

    def differences(self):
        """Group prevalence in the selection minus prevalence in the comparison set."""
        other = self.report["other_count"]
        if not other or not self.total:
            raise InvalidInputError("Compare two nonempty selections")
        rows = [(g["key"], g["stats"]["runs"] / self.total - g["other"]["runs"] / other) for g in self.groups]
        return sorted(rows, key=lambda pair: -abs(pair[1]))

    def associations(self):
        """Rank groups by observed mean reward. This does not estimate causation."""
        rows = [(g["key"], g["mean_reward"]) for g in self.groups if g["mean_reward"] is not None]
        return sorted(rows, key=lambda pair: -pair[1])


class QueryClient:
    def query(
        self,
        prefix,
        where=None,
        *,
        order=None,
        limit=100,
        group=None,
        bins=None,
        vector=None,
        compare=None,
        context=None,
        diverge=None,
        history=False,
        history_plan=False,
        reuse_history_index=False,
        catalog_snapshot=False,
        cold=False,
        vocabulary=None,
        decoder=None,
        persist=False,
    ) -> Selection:
        """Count and optionally group all matches, then return up to limit IDs in one call.

        Use limit=0 for counts only. Pass vocabulary as a sequence of bytes per token ID
        (None for gaps). Reuse result.report['decoder'] on the same warm namespace.
        persist=True replaces the durable projection for this collection. It requires
        ingest and replay access. For decoded runs, include all desired literals and
        step fields in the request. Resupply the vocabulary for new terms after restart.
        """
        plan = dict(
            filter=None if where is None else where.wire,
            order=order,
            limit=limit,
            group=group,
            bins=bins,
            vector=vector,
            compare=None if compare is None else compare.wire,
            context=context,
            diverge=None if diverge is None else [format_run_id(i) for i in diverge],
        )
        body = {"prefix": prefix, "query": plan, "history": history, "cold": cold}
        if history_plan:
            body["history_plan"] = True
        if reuse_history_index is not False:
            body["reuse_history_index"] = reuse_history_index
        if not history_plan or decoder is not None:
            body["decoder"] = decoder
        if catalog_snapshot:
            body["catalog_snapshot"] = True
        if vocabulary is not None:
            body["vocabulary"] = [None if p is None else p.hex() for p in vocabulary]
        path = "/v1/s3/query/index" if persist else "/v1/s3/query"
        return Selection(self._post(path, body, timed=True))
