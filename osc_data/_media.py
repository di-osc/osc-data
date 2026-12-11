"""Shared Python fields for media backed by NumPy and native codecs."""

from pathlib import Path
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


class MediaModel(BaseModel):
    """Common ID, source, and mutable array for Python media objects."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True, validate_assignment=True, extra="ignore"
    )

    id: str = Field(default_factory=lambda: uuid4().hex)
    uri: str | Path | None = Field(None, description="URL or local file path.")
    data: np.ndarray | None = Field(None, description="Mutable media samples or pixels.")

    @field_validator("data", mode="before")
    @classmethod
    def _coerce_data(cls, value: object) -> object:
        """Convert sequence input to an array without copying existing arrays.

        Args:
            value: The supplied NumPy array, list, tuple, or None.
        Returns:
            A NumPy array for sequence input, otherwise the original value.
        Example:
            >>> MediaModel(data=[0, 1]).data.tolist()
            [0, 1]
        """
        return np.asarray(value) if isinstance(value, (list, tuple)) else value
