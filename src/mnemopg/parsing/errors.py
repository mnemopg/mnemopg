class ParsingError(Exception):
    retryable: bool = False


class PdfParseError(ParsingError):
    """The PDF cannot be processed by the text parser."""
