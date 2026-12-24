"""Document classification and access-control metadata."""

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum


class DocumentClassification(StrEnum):
    """Supported enterprise document classification levels."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


@dataclass(frozen=True)
class DocumentSecurityMetadata:
    """Explicit security policy attached to an ingested document."""

    classification: DocumentClassification = DocumentClassification.INTERNAL
    owner_id: str = ""
    department: str = ""
    allowed_roles: tuple[str, ...] = ()

    def __post_init__(self):
        try:
            classification = DocumentClassification(self.classification)
        except ValueError as exc:
            raise ValueError("Unsupported document classification.") from exc

        object.__setattr__(self, "classification", classification)

        for field_name in ("owner_id", "department"):
            value = getattr(self, field_name)

            if not isinstance(value, str):
                raise ValueError(f"{field_name} must be a string.")

            object.__setattr__(self, field_name, value.strip())

        if isinstance(self.allowed_roles, str):
            raise ValueError("allowed_roles must be a collection of role names.")

        try:
            supplied_roles = tuple(self.allowed_roles)
        except TypeError as exc:
            raise ValueError("allowed_roles must be iterable.") from exc

        if any(not isinstance(role, str) or not role.strip() for role in supplied_roles):
            raise ValueError("Every allowed role must be a non-empty string.")

        roles = tuple(dict.fromkeys(role.strip().lower() for role in supplied_roles))

        object.__setattr__(self, "allowed_roles", roles)

    def to_metadata(self, policy_configured: bool = True) -> dict:
        """Return ChromaDB-compatible scalar metadata."""

        return {
            "classification": self.classification.value,
            "owner_id": self.owner_id,
            "department": self.department,
            "allowed_roles": json.dumps(
                list(self.allowed_roles),
                separators=(",", ":"),
            ),
            "access_policy_configured": policy_configured,
            **{
                "allowed_role_" + hashlib.sha256(role.encode("utf-8")).hexdigest()[:24]: True
                for role in self.allowed_roles
            },
        }
