"""
queue/kafka_producer.py

Production Kafka producer with idempotence, delivery guarantees,
retry logic, and structured message serialisation.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Callable, Optional

from scalability.schemas.cluster_config import KafkaConfig

logger = logging.getLogger(__name__)


class KafkaMessageProducer:
    """
    Wraps kafka-python's KafkaProducer for production use.

    Configuration enforces:
    * **Idempotent delivery** (``enable_idempotence=True``) — deduplicates
      retries at the broker, preventing duplicate messages.
    * **``acks="all"``** — the leader waits for all in-sync replicas to
      acknowledge before confirming, preventing data loss.
    * **Synchronous flush** on :meth:`close` to drain the outgoing buffer.

    Args:
        config:          Kafka configuration (bootstrap servers, topic, …).
        on_delivery_err: Optional callback called with (topic, exc) when a
                         message cannot be delivered after all retries.
    """

    def __init__(
        self,
        config: KafkaConfig,
        on_delivery_err: Optional[Callable[[str, Exception], None]] = None,
    ) -> None:
        self.config = config
        self.on_delivery_err = on_delivery_err or self._default_error_handler
        self._producer: Any = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def send(
        self,
        message: dict[str, Any],
        topic: Optional[str] = None,
        key: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        """
        Send a message to Kafka.

        A ``message_id`` (UUID4) and ``produced_at`` (Unix timestamp) are
        injected automatically for idempotency tracking and observability.

        Args:
            message: Payload dict — will be JSON-serialised.
            topic:   Override the configured topic for this message.
            key:     Optional partition key (string → UTF-8 bytes).
            headers: Optional key/value metadata headers.
        """
        enriched = {
            "message_id": str(uuid.uuid4()),
            "produced_at": time.time(),
            **message,
        }

        target_topic = topic or self.config.topic
        serialised = json.dumps(enriched, default=str).encode("utf-8")
        key_bytes = key.encode("utf-8") if key else None
        header_list = (
            [(k, v.encode("utf-8")) for k, v in headers.items()]
            if headers
            else []
        )

        future = self.producer.send(
            target_topic,
            value=serialised,
            key=key_bytes,
            headers=header_list,
        )
        future.add_errback(lambda exc: self.on_delivery_err(target_topic, exc))
        logger.debug(
            "Produced message_id=%s to topic=%s",
            enriched["message_id"],
            target_topic,
        )

    def send_batch(
        self,
        messages: list[dict[str, Any]],
        topic: Optional[str] = None,
    ) -> tuple[int, int]:
        """
        Send a batch of messages.

        Returns:
            Tuple of (success_count, failure_count).
        """
        success = 0
        failure = 0
        for msg in messages:
            try:
                self.send(msg, topic=topic)
                success += 1
            except Exception as exc:
                logger.error("Failed to enqueue message: %s", exc)
                failure += 1
        self.producer.flush(timeout=30)
        logger.info(
            "Batch produced to %s: success=%d failed=%d",
            topic or self.config.topic, success, failure,
        )
        return success, failure

    def flush(self, timeout: float = 30.0) -> None:
        """Flush outstanding messages to the broker."""
        self.producer.flush(timeout=timeout)

    def close(self, timeout: float = 30.0) -> None:
        """Flush and close the producer."""
        if self._producer is not None:
            try:
                self._producer.flush(timeout=timeout)
                self._producer.close(timeout=timeout)
                logger.info("KafkaMessageProducer closed")
            except Exception as exc:
                logger.error("Error closing Kafka producer: %s", exc)
            finally:
                self._producer = None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "KafkaMessageProducer":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @property
    def producer(self) -> Any:
        if self._producer is None:
            self._producer = self._connect()
        return self._producer

    def _connect(self) -> Any:
        try:
            from kafka import KafkaProducer  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "kafka-python is not installed. pip install kafka-python"
            ) from exc

        kwargs: dict[str, Any] = {
            "bootstrap_servers": self.config.bootstrap_servers,
            "acks": self.config.acks,
            "enable_idempotence": self.config.enable_idempotence,
            "retries": self.config.max_retries,
            "retry_backoff_ms": self.config.retry_backoff_ms,
            "request_timeout_ms": self.config.request_timeout_ms,
            "value_serializer": None,  # we serialise manually for control
        }

        if self.config.security_protocol != "PLAINTEXT":
            kwargs["security_protocol"] = self.config.security_protocol
        if self.config.sasl_mechanism:
            kwargs["sasl_mechanism"] = self.config.sasl_mechanism
        if self.config.sasl_username:
            kwargs["sasl_plain_username"] = self.config.sasl_username
        if self.config.sasl_password:
            kwargs["sasl_plain_password"] = self.config.sasl_password

        producer = KafkaProducer(**kwargs)
        logger.info(
            "KafkaProducer connected to %s (topic=%s idempotent=%s)",
            self.config.bootstrap_servers,
            self.config.topic,
            self.config.enable_idempotence,
        )
        return producer

    @staticmethod
    def _default_error_handler(topic: str, exc: Exception) -> None:
        logger.error("Kafka delivery failure on topic '%s': %s", topic, exc)
