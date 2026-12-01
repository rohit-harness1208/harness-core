"""The adaptive agent's system prompt: the client's own prompt, plus how to use
the ``tool`` meta-tool, plus the supplied design system."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any, Optional, Sequence

from langchain_core.messages import SystemMessage

from control_plane.agent.adaptive.design import DesignSystem
from control_plane.agent.adaptive.ui.modes import mode_block

FRAGMENT_PATH = Path(__file__).with_name("system_prompt.md")


@cache
def fragment() -> str:
    """The markdown fragment (read once)."""
    return FRAGMENT_PATH.read_text(encoding="utf-8").strip()


DATA_REFS = """### Showing data without copying it
Each result of a data tool ends with a handle, like `[result r2 from query_data: 10 rows, fields hcp, trx]`.
A `kind: "react"` card does NOT type those values into its source. It asks for them by handle and reads
them as `DATA`:
- the call passes `data: {rows: "r2"}` next to `source`; the tool you create forwards it as
  `'data': args.get('data')` inside `ui_artifact`;
- the source reads `DATA.rows` (a list of row objects keyed by field name; any other JSON result keeps
  its own shape) and never declares `DATA` itself;
- write only the layout and how the fields are shown (labels, formatting, sorting, charts): what you
  write is the cost of the card, so keep the source short;
- a handle comes from a result of the current conversation; if you need other numbers, run the data
  tool again for them first. Compute totals and derived columns in the query, or in the component.
Example (the tool forwards `data`): `data: {rows: "r2"}`, source
`import {Card, Table} from '@design-system'; export default function App(){ return <Card title="Top prescribers"><Table columns={['HCP','Rx']} rows={DATA.rows.map(r => [r.hcp, r.trx])}/></Card>; }`"""


def section(
    design: Optional[DesignSystem] = None,
    modes: Optional[Sequence[str]] = None,
    core: str = "",
    tail: str = "",
    extra: str = "",
) -> str:
    """What the adaptive add-on adds to the client's own prompt: the fragment (how to
    use the ``tool`` meta-tool) + the design-system block (+ the UI-mode guide when
    ``modes`` is given) + ``core`` (the frozen skill index) + ``tail``. The tail
    (per-request prefetched skills) is last so everything before it stays
    byte-identical across turns (cache prefix)."""
    parts = [fragment()]
    if design is not None and (not design.empty or design.has_catalog):
        parts.append(design.describe())
    else:
        parts.append("No design system was supplied for this session.")
    if modes is not None:
        parts.append(mode_block(design, modes))
    parts += [extra.strip(), core.strip(), tail.strip()]
    return "\n\n".join(p for p in parts if p)


def compose(
    base: str,
    design: Optional[DesignSystem] = None,
    modes: Optional[Sequence[str]] = None,
    core: str = "",
    tail: str = "",
) -> str:
    """``base`` + ``section(...)``."""
    return "\n\n".join(
        p for p in (base.strip(), section(design, modes, core, tail)) if p
    )


class AdaptivePrompt:
    """Wraps the turn's ``SystemPrompt``; same interface (``message``,
    ``for_model``), rendered once."""

    def __init__(
        self,
        base: Any,
        design: Optional[DesignSystem] = None,
        modes: Optional[Sequence[str]] = None,
        core: str = "",
        tail: str = "",
    ) -> None:
        self.base = base
        self.design = design
        self.modes = modes
        self.core = core
        self.tail = tail
        self._text: Optional[str] = None

    def message(self) -> SystemMessage:
        if self._text is None:
            self._text = compose(
                self.base.message().content or "",
                self.design,
                self.modes,
                self.core,
                self.tail,
            )
        return SystemMessage(self._text)

    def for_model(self) -> Any:
        return self.base.for_model()


__all__ = ["AdaptivePrompt", "FRAGMENT_PATH", "compose", "fragment", "section"]
