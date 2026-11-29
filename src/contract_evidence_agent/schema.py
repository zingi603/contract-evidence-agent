"""The structured answer the agent must return. Pydantic AI validates the model's output against
this, and asks the model to try again if it doesn't fit."""

from pydantic import BaseModel, Field


class ClauseFinding(BaseModel):
    found: bool = Field(description="True only if the contract contains this kind of clause.")
    answer: str = Field(
        description="One or two sentences a lawyer can act on: what the clause says, or why "
        "you concluded there is none."
    )
    quotes: list[str] = Field(
        default_factory=list,
        description="Exact sentences copied from the contract that prove the answer, each at "
        "least six words, copied character for character with no ellipses or edits. "
        "Empty if found is false.",
    )
