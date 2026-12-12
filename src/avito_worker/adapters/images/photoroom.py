"""Cloud segmentation returning only the foreground mask from Photoroom."""

import asyncio
from decimal import Decimal

import aiohttp

from avito_worker.application.api_usage import UsageMeter
from avito_worker.config import Settings

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_URL = "https://sdk.photoroom.com/v1/segment"
_MAX_UNCERTAINTY = 0.6


class SegmentationUnavailable(RuntimeError):
    """The provider did not return a usable response."""


class Photoroom:
    def __init__(
        self, api_key: str, meter: UsageMeter | None = None, cost: Decimal | None = None,
    ) -> None:
        self.api_key = api_key
        self.meter = meter or UsageMeter()
        self.cost = cost
        self.version = (
            "photoroom-alpha-v1-sandbox" if api_key.startswith("sandbox_") else "photoroom-alpha-v1"
        )

    async def segment(self, jpeg: bytes) -> bytes:
        form = aiohttp.FormData()
        form.add_field("image_file", jpeg, filename="photo.jpg", content_type="image/jpeg")
        form.add_field("channels", "alpha")
        try:
            async with self.meter.request("photoroom", "segment", model=self.version) as event:
                async with aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=30, connect=5), trust_env=False,
                ) as session:
                    async with session.post(
                        _URL, data=form, headers={"X-Api-Key": self.api_key}, allow_redirects=False,
                    ) as response:
                        if response.status != 200 or response.content_type != "image/png":
                            raise SegmentationUnavailable("Invalid segmentation response")
                        event.provider_request_id = response.headers.get("x-request-id")
                        if self.cost is not None and not self.api_key.startswith("sandbox_"):
                            event.set_cost(self.cost, "USD", "estimated")
                        uncertainty = response.headers.get("x-uncertainty-score")
                        if uncertainty is not None and not (
                            0 <= float(uncertainty) < _MAX_UNCERTAINTY
                        ):
                            raise SegmentationUnavailable("The mask failed the uncertainty check")
                        data = bytearray()
                        async for chunk in response.content.iter_chunked(64 * 1024):
                            data.extend(chunk)
                            if len(data) > _MAX_RESPONSE_BYTES:
                                raise SegmentationUnavailable("Segmentation response was too large")
                        return bytes(data)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            raise SegmentationUnavailable("Segmentation service unavailable") from None


def build_segmentation(settings: Settings, meter: UsageMeter | None = None) -> Photoroom | None:
    settings.validate_background_provider()
    if settings.background_mode != "photoroom":
        return None
    return Photoroom(
        settings.photoroom_api_key.get_secret_value(), meter, settings.photoroom_cost_usd,
    )
