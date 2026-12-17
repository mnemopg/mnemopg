from functools import partial
from uuid import UUID

from fastapi import APIRouter

from mnemopg import qa
from mnemopg.api.dependencies import (
    EmbeddingProviderDep,
    GenerationOptionsDep,
    LLMProviderDep,
    SessionScopeDep,
    SettingsDep,
)
from mnemopg.api.schemas import AskRequest, AskResponse
from mnemopg.embedding_profiles import provider_for_profile

router = APIRouter(tags=["qa"])


@router.post("/collections/{collection_id}/ask", response_model=AskResponse)
def ask_question(
    collection_id: UUID,
    body: AskRequest,
    session_scope: SessionScopeDep,
    embedding_provider: EmbeddingProviderDep,
    llm: LLMProviderDep,
    options: GenerationOptionsDep,
    settings: SettingsDep,
):
    result = qa.answer_question(
        session_scope,
        body.question,
        collection_id,
        embedding_provider=embedding_provider,
        llm=llm,
        top_k=settings.generation.top_k,
        requested_top_k=body.top_k,
        resolve_provider=partial(provider_for_profile, settings),
        min_score=settings.generation.min_score,
        options=options,
    )
    return AskResponse.model_validate(result, from_attributes=True)
