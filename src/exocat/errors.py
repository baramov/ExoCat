"""Error types shared by the core and the interfaces."""

from __future__ import annotations

from typing import Any


class ExoCatError(Exception):
    kind = "error"

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.kind, "message": self.message, "hint": self.hint}


class ConfigError(ExoCatError):
    kind = "config"


class ContractError(ExoCatError):
    kind = "contract"


class DataError(ExoCatError):
    kind = "data"


class DatasetError(ExoCatError):
    kind = "dataset"

    def __init__(self, dataset: str, message: str, *, hint: str | None = None) -> None:
        super().__init__(message, hint=hint)
        self.dataset = dataset

    def __str__(self) -> str:
        return f"{self.dataset}: {self.message}"

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["dataset"] = self.dataset
        return payload


class ExportError(ExoCatError):
    kind = "export"


class VerificationError(ExoCatError):
    kind = "verify"


class ExternalToolError(ExoCatError):
    kind = "external"
