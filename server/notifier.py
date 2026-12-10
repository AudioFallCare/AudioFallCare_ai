"""
Spring 백엔드로 낙상 알림 전송
"""
import logging
from datetime import datetime

import httpx

from server.config import settings

logger = logging.getLogger(__name__)


async def notify_fall(
    guardian_id: int,
    recorder_id: int,
    confidence: float,
    sound_type: str,
) -> bool:
    """
    Spring 백엔드에 낙상 감지 알림을 전송한다.

    Returns:
        True if notification was sent successfully, False otherwise.
    """
    payload = {
        "guardianId": guardian_id,
        "recorderId": recorder_id,
        "confidence": confidence,
        "soundType": sound_type,
        "detectedAt": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    }

    url = f"{settings.SPRING_SERVER_URL}/api/internal/fall"
    # 백엔드 /api/internal/** 는 X-API-Key 헤더를 검사한다 (InternalApiKeyFilter)
    headers = {"X-API-Key": settings.INTERNAL_API_KEY} if settings.INTERNAL_API_KEY else {}

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            logger.info("Fall notification sent: guardianId=%s confidence=%.4f", guardian_id, confidence)
            return True
    except httpx.HTTPStatusError as e:
        logger.error("Spring server returned %s: %s", e.response.status_code, e.response.text)
    except httpx.ConnectError:
        logger.error("Cannot connect to Spring server at %s", url)
    except Exception:
        logger.exception("Unexpected error sending fall notification")

    return False
