"""The suite's age fail-safe for real-person input: argus-curator's MiVOLO estimates over HTTP.

The pose library may be built from real photos, and the suite keeps any frame where a face or a body reads under 18
out of it (background people included). The shared fail-closed parser and HTTP client live in
:mod:`argus_cortex.moderation.age` and are re-exported here alongside puppet's :class:`AgeEstimator` protocol:

* :class:`AgeEstimator` is the protocol: :meth:`~AgeEstimator.min_age` gives the lowest estimate over every face and
  body in one image, ``None`` when there is nobody to estimate, and raises :class:`AgeUnavailable` when the check
  cannot vouch for the image (service down, an error answer, a face or body without an estimate, a body pass that
  did not run, or an estimator that is not one of the accepted *sources*, by default only ``mivolo``). Callers
  **fail closed**: an image that raised, or read ``None``, is excluded.
* :class:`HttpAgeEstimator` (:class:`argus_cortex.moderation.age.AgeClient`) posts the image bytes to the URL in the
  settings (``ARGUS_PUPPET_AGE_URL``, else the suite-wide ``ARGUS_CURATOR_URL``; never a URL a caller supplied),
  carrying curator's token (``ARGUS_CURATOR_API_TOKEN``) when one is set. Nothing is written.

An estimate is a tool's reading of an image, never a stated age. Nothing is sent anywhere unless a caller asks for
the check and a URL is configured.
"""

from __future__ import annotations

from typing import Protocol

from argus_cortex.moderation.age import (
    ADULT_AGE,
    DEADLINE_S,
    DEFAULT_SOURCES,
    MAX_REPLY_BYTES,
    TIMEOUT_S,
    AgeClient,
    AgeUnavailable,
    min_age_from_payload,
    parse_age_years,
)

HttpAgeEstimator = AgeClient

__all__ = [
    "ADULT_AGE",
    "DEADLINE_S",
    "DEFAULT_SOURCES",
    "MAX_REPLY_BYTES",
    "TIMEOUT_S",
    "AgeClient",
    "AgeEstimator",
    "AgeUnavailable",
    "HttpAgeEstimator",
    "min_age_from_payload",
    "parse_age_years",
]


class AgeEstimator(Protocol):
    def min_age(self, data: bytes) -> float | None:
        """The lowest age estimate over every face and body in the image, in years; ``None`` when there is no face
        or body to estimate. Raises :class:`AgeUnavailable`."""
        ...
