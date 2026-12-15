"""Plan document (agent-contract §4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from nomad.yaml_lines import LineMap, load_yaml


class Group(BaseModel):
    """One group of the plan, and the PKIR document (or documents) that realize it.

    A group may name **more than one** document, because a document can be pinned to one shape
    binding while the task binds several. `assume` is what pins it -- `examples/rmsnorm.pkir.yaml`
    says `K == 256`, the attention block's `norm` says `D == 1024` -- and a pin is often forced:
    PKIR v0.3's `elementwise` operand must be a literal, so an RMSNorm mean divisor cannot be the
    symbol it divides by, and the head templates' `tile.k` *is* the head dimension (docs/blockers.md
    B13). One document per binding is then the only sound spelling, and the gates pick between them
    by evaluating each document's own `assume` at each binding (`harness/check.py`).

    Two spellings, one meaning:

    ```text
    pkir: kernels/norm.pkir.yaml                 # one document, as every plan has always written it
    pkir: [kernels/norm_d1024.pkir.yaml,         # several, in plan order
           kernels/norm_d256.pkir.yaml]
    ```

    The list form is normalized into `pkir` (the first document) plus `variants` (the rest) rather
    than making `pkir` a union, because `group.pkir` is read as a `str` by the cost model, by
    `nomad init`'s scaffold check and by G1's duplicate-path check -- none of which this change
    touches, and all of which would break on a list. `documents` is the full tuple and is what the
    gates iterate. `model_dump` re-emits whichever spelling the group uses, so a plan that names
    several documents never loses one by being round-tripped through the schema.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    pattern: str
    ops: list[str]
    #: The group's first document. Always a `str`, for every reader that wants *a* document.
    pkir: str
    #: The group's remaining documents, in plan order; empty for the single-document spelling.
    variants: tuple[str, ...] = Field(default_factory=tuple)

    @model_validator(mode="before")
    @classmethod
    def _accept_a_document_list(cls, data: Any) -> Any:
        """Accept `pkir:` as a list of documents, normalizing it to `pkir` + `variants`."""
        if not isinstance(data, dict) or not isinstance(data.get("pkir"), (list, tuple)):
            return data
        documents = [str(item) for item in data["pkir"]]
        if not documents:
            raise ValueError("`pkir` names no document; a group needs at least one")
        if "variants" in data:
            raise ValueError("`pkir` as a list already names every document; drop `variants`")
        duplicates = sorted({name for name in documents if documents.count(name) > 1})
        if duplicates:
            # Two identical documents would cover exactly the same bindings, which selection has to
            # refuse as ambiguous anyway. Say so here, where the file name is in hand.
            raise ValueError(f"`pkir` names {duplicates} more than once")
        return {**data, "pkir": documents[0], "variants": tuple(documents[1:])}

    @model_serializer(mode="wrap")
    def _dump_documents(self, handler: Any) -> dict[str, Any]:
        """Dump the spelling the group was written in: a bare string, or the whole list."""
        data = dict(handler(self))
        data.pop("variants", None)
        documents = self.documents
        data["pkir"] = documents[0] if len(documents) == 1 else list(documents)
        return data

    @property
    def documents(self) -> tuple[str, ...]:
        """Every PKIR document this group names, in plan order. Never empty."""
        return (self.pkir, *self.variants)


class Rewrite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule: str


class PlanDoc(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan: Literal[0]
    graph: str
    groups: list[Group]
    layouts: dict[str, str] = Field(default_factory=dict)
    rewrites: list[Rewrite] = Field(default_factory=list)

    def group(self, group_id: str) -> Group:
        for group in self.groups:
            if group.id == group_id:
                return group
        raise KeyError(group_id)

    def documents(self) -> tuple[str, ...]:
        """Every PKIR document the plan names, group by group, in plan order."""
        return tuple(path for group in self.groups for path in group.documents)


def load_plan(path: str | Path) -> tuple[PlanDoc, LineMap]:
    data, lines = load_yaml(path)
    return PlanDoc.model_validate(data), lines


def plan_to_dict(plan: PlanDoc) -> dict:
    return plan.model_dump()
