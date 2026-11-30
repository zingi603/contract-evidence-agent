"""The structured answer the agent must return. Pydantic AI validates the model's output against
this, and asks the model to try again if it doesn't fit."""

from pydantic import BaseModel, Field


class ClauseFinding(BaseModel):
    # Listed first so the model sorts out near-misses before it decides `found`. Without this
    # field, the dev eval showed the model writing "the contract has no such clause; the closest
    # provision is..." and still setting found to true.
    related_not_matching: str = Field(
        default="",
        description="Provisions that are close to this clause type but don't meet its "
        "definition, and why. Leave empty if none.",
    )
    found: bool = Field(
        description="True only if at least one provision meets the clause type's definition. "
        "False if the only candidates are the related ones above."
    )
    answer: str = Field(
        description="One or two sentences a lawyer can act on: what the matching provision says, "
        "or why there is none."
    )
    quotes: list[str] = Field(
        default_factory=list,
        description="Exact sentences copied from the contract from the matching provisions only, "
        "each at least six words, copied character for character with no ellipses or edits. "
        "Empty if found is false.",
    )
