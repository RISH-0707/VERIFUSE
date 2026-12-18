"""User-facing errors. The CLI and web app turn these into clean messages, never tracebacks."""


class VeriFuseError(Exception):
    """Base class for errors a user can act on."""


class UnsupportedInputError(VeriFuseError):
    """File type we do not analyse (e.g. .exe, .docx)."""


class CorruptInputError(VeriFuseError):
    """File has a supported extension but cannot be decoded."""


class InputTooLargeError(VeriFuseError):
    """File or text exceeds the limits in config."""
