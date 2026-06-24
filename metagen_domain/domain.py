"""Assemble the metamaterials Domain for the generic machinery.

`build_domain()` bundles the tools (→ copilot), scorers (→ eval harness), and
system prompt/docs into a `dsl_copilot_core.Domain`. The studio and the headless
benchmark both consume this; neither hard-codes the metamaterial specifics.
"""
from __future__ import annotations

from dsl_copilot_core import Domain

from .prompt import dsl_api_docs, system_text
from .scorers import make_scorer
from .tools import build_tools

_DOMAIN: Domain | None = None


def build_domain(*, scorer_resolution: int = 33) -> Domain:
    """Memoized — rendering the DSL docs is ~6k tokens of work."""
    global _DOMAIN
    if _DOMAIN is None:
        _scorer = make_scorer(scorer_resolution)
        _DOMAIN = Domain(
            name='metamaterials',
            tools=build_tools(),
            scorers={'open': _scorer, 'inverse_design': _scorer,
                     'reconstruction': _scorer, 'material_understanding': _scorer},
            system_text=system_text(),
            docs=dsl_api_docs())
    return _DOMAIN
