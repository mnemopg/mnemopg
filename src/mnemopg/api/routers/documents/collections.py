from fastapi import APIRouter

from mnemopg import documents
from mnemopg.api.dependencies import SessionDep
from mnemopg.api.schemas import CollectionCreate, CollectionResponse

router = APIRouter(tags=["collections"])


@router.post("/collections", status_code=201, response_model=CollectionResponse)
def create_collection(data: CollectionCreate, session: SessionDep):
    collection = documents.create_collection(session, name=data.name, description=data.description)
    return CollectionResponse.model_validate(collection)
