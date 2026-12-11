class DocumentsError(Exception):
    """База для доменных ошибок. Про HTTP не знает."""

    code = "documents_error"


class InvalidFilename(DocumentsError):
    code = "invalid_filename"


class FileTooLarge(DocumentsError):
    code = "file_too_large"


class UnsupportedFileType(DocumentsError):
    code = "unsupported_file_type"


class CollectionNotFound(DocumentsError):
    code = "collection_not_found"


class DocumentNotFound(DocumentsError):
    code = "document_not_found"


class CollectionAlreadyExists(DocumentsError):
    code = "collection_already_exists"
