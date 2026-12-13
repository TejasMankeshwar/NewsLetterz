"""
NewsLetterz Gmail Sender
Sends the HTML digest with inline CID AI-generated images via the Gmail API.
"""

import base64
import time
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from src.config import SUBJECT_PREFIX, logger
from src.image_generator import GeneratedImage


def was_digest_sent_today(service, date_str: str, lookback_hours: int = 20) -> bool:
    """
    Check whether today's digest email has already been sent.

    Prevents duplicate emails if both a morning cron-job trigger and backup
    GitHub Actions schedule run on the same day.
    """
    cutoff_epoch = int(time.time()) - (lookback_hours * 3600)
    query = f'subject:"{SUBJECT_PREFIX} – {date_str}" after:{cutoff_epoch}'
    try:
        results = (
            service.users()
            .messages()
            .list(userId="me", q=query, maxResults=1)
            .execute()
        )
        return len(results.get("messages", [])) > 0
    except Exception as exc:
        logger.warning(f"Could not check for existing digest: {exc}")
        return False


def build_mime_message(
    to: str,
    subject: str,
    html_content: str,
    images: list[GeneratedImage | None],
) -> MIMEMultipart:
    """Assemble a multipart/related MIME message with inline CID image attachments."""
    message = MIMEMultipart("related")
    message["to"] = to
    message["subject"] = subject

    html_part = MIMEText(html_content, "html", "utf-8")
    message.attach(html_part)

    for img in images:
        if img is None:
            continue
        subtype = img.mime_type.split("/")[-1] if "/" in img.mime_type else "jpeg"
        img_part = MIMEImage(img.data, _subtype=subtype)
        img_part.add_header("Content-ID", f"<{img.cid}>")
        img_part.add_header("Content-Disposition", "inline", filename=img.filename)
        message.attach(img_part)

    return message


def send_digest(
    service,
    to: str,
    html_content: str,
    images: list[GeneratedImage | None],
    date_str: str,
) -> dict | None:
    """Send the digest email with inline images via the Gmail API."""
    subject = f"{SUBJECT_PREFIX} – {date_str}"
    message = build_mime_message(to=to, subject=subject, html_content=html_content, images=images)

    raw_message = base64.urlsafe_b64encode(message.as_bytes()).decode("utf-8")
    body = {"raw": raw_message}

    try:
        result = service.users().messages().send(userId="me", body=body).execute()
        logger.info(f"Digest sent to {to} (Message ID: {result['id']})")
        return result
    except Exception as exc:
        logger.error(f"Failed to send digest: {exc}")
        return None
