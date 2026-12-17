"""Check claims from a live call against the company's 10-K as they come in.

The same two stages as the batch contradiction finder (app.contradictions.check): hybrid
search finds the claim's top 10-K passages, then the verifier judges each pair, and a
contradiction counts only if its 10-K quote is found in the passage. Only the call side
differs: the claim and its quote come from the live transcript.
"""

from dataclasses import dataclass

import asyncpg

from app.contradictions.check import (
    DEFAULT_K,
    Claim,
    ClaimCheck,
    candidates,
    describe_filing,
    verify,
    with_paragraph,
)
from app.embeddings import EmbeddingClient
from app.live import analyst
from app.llm import LLMClient


@dataclass(frozen=True)
class CallContext:
    call_id: int
    ticker: str
    company: str
    name: str  # "Q3 2020 earnings call"


async def call_context(conn: asyncpg.Connection, call_id: int) -> CallContext | None:
    row = await conn.fetchrow(
        "select ticker, company, fiscal_year, quarter from calls where id = $1", call_id
    )
    if row is None:
        return None
    name = f"Q{row['quarter']} {row['fiscal_year']} earnings call"
    return CallContext(call_id, row["ticker"], row["company"], name)


class FlagChecker:
    def __init__(
        self,
        pool: asyncpg.Pool,
        llm: LLMClient,
        embeddings: EmbeddingClient,
        call: CallContext,
        *,
        model: str | None = None,
        k: int = DEFAULT_K,
    ) -> None:
        self._pool = pool
        self._llm = llm
        self._embeddings = embeddings
        self.call = call
        self._model = model
        self._k = k
        # Descriptions of the 10-Ks the candidates come from, by document ID.
        self._filings: dict[int, str] = {}

    async def check(self, claim: analyst.Claim) -> ClaimCheck:
        said = Claim(claim.type, claim.claim, claim.speaker, claim.quote.text)
        async with self._pool.acquire() as conn:
            ticker = self.call.ticker
            hits = await candidates(conn, self._embeddings, said, ticker=ticker, k=self._k)
            missing = [h.document_id for h in hits if h.document_id not in self._filings]
            if missing:
                for r in await conn.fetch(
                    "select id, form, fiscal_year, filed from documents"
                    " where id = any($1::bigint[])",
                    missing,
                ):
                    self._filings[r["id"]] = describe_filing(r)
        result = await verify(
            self._llm,
            said,
            hits,
            company=self.call.company,
            call=self.call.name,
            filings=self._filings,
            model=self._model,
        )
        if result.contradictions:
            async with self._pool.acquire() as conn:
                result.pairs = [await with_paragraph(conn, p) for p in result.pairs]
        return result
