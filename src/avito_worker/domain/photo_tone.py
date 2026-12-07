"""Low-resolution luminance measurements used by the photo stage."""

from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class ToneProfile:
    median: float
    spread: float
    subject_median: float | None = None


def reference_tone(profiles: list[ToneProfile]) -> ToneProfile:
    subjects = [
        profile.subject_median for profile in profiles if profile.subject_median is not None
    ]
    return ToneProfile(
        median(profile.median for profile in profiles),
        median(profile.spread for profile in profiles),
        median(subjects) if subjects else None,
    )


def match_tone(profile: ToneProfile, reference: ToneProfile) -> tuple[int, int]:
    # Keep corrections bounded and avoid exaggerating noise in almost flat regions.
    brightness = min(120, max(84, round(100 * reference.median / max(profile.median, 1))))
    if min(profile.spread, reference.spread) < 8:
        return brightness, 100
    adjusted_spread = profile.spread * brightness / 100
    contrast = min(120, max(84, round(100 * reference.spread / adjusted_spread)))
    return brightness, contrast
