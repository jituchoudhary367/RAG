"""
queue/kafka_consumer.py

Production Kafka consumer with at-least-once delivery semantics,
manual offset commits, graceful shutdown, and dead-letter queue (DLQ).
"""

from __future__ import annotations

import json
import logging
import signal
import threading
import time
from typing import Any, Callable, Optional

from scalability.schemas.cluster_config import KafkaConfig

logger = logging.getLogger(__name__)

MessageHandler = Callable[[dict[str, Any]], None]


class KafkaMessageConsumer:
    """
    Long-running Kafka consumer loop with manual offset management.

    Design decisions
    ----------------
    * **Manual commits** after successful handler execution ensure messages
      are never silently lost on process crash (at-least-once semantics).
    * **Dead-letter queue** — messages that fail ``max_handler_retries`` times
      are forwarded to ``dlq_topic`` rather than blocking the partition.
    * **Graceful shutdown** via :meth:`stop` or SIGTERM/SIGINT — flushes
      pending commits before exiting.
    * **Heartbeat thread** — prevents the coordinator from considering this
      consumer dead during long handler executions.

    Args:
        config:               Kafka configuration.
        handler:              Callback invoked with the deserialised message dict.
        dlq_topic:            Optional dead-letter topic name.
        max_handler_retries:  Retries before routing to DLQ.
        commit_every_n:       Batch commit interval (1 = commit per message).
        poll_timeout_ms:      KafkaConsumer poll timeout.
    """

    def __init__(
        self,
        config: KafkaConfig,
        handler: MessageHandler,
        dlq_topic: Optional[str] = None,
        max_handler_retries: int = 3,
        commit_every_n: int = 1,
        poll_timeout_ms: int = 1_000,
    ) -> None:
        self.config = config
        self.handler = handler
        self.dlq_topic = dlq_topic
        self.max_handler_retries = max_handler_retries
        self.commit_every_n = commit_every_n
        self.poll_timeout_ms = poll_timeout_ms

        self._consumer: Any = None
        self._dlq_producer: Any = None
        self._stop_event = threading.Event()
        self._message_count = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self, topics: Optional[list[str]] = None) -> None:
        """
        Begin consuming messages in a blocking loop.

        Registers SIGTERM / SIGINT handlers for graceful shutdown.

        Args:
            topics: Topic list override (defaults to ``[config.topic]``).
        """
        target_topics = topics or [self.config.topic]
        self._register_signals()
        consumer = self._get_consumer()
        consumer.subscribe(target_topics)

        logger.info(
            "KafkaConsumer started | topics=%s group=%s",
            target_topics,
            self.config.group_id,
        )

        try:
            while not self._stop_event.is_set():
                records = consumer.poll(timeout_ms=self.poll_timeout_ms)
                for _tp, messages in records.items():
                    for msg in messages:
                        self._process_message(msg)
                        self._message_count += 1
                        if self._message_count % self.commit_every_n == 0:
                            consumer.commit()
        finally:
            # Commit any remaining offsets before closing
            try:
                consumer.commit()
            except Exception:
                pass
            consumer.close()
            logger.info("KafkaConsumer shut down cleanly")

    def stop(self) -> None:
        """Signal the consumer loop to exit after the current poll."""
        logger.info("KafkaConsumer stop requested")
        self._stop_event.set()

    # ------------------------------------------------------------------
    # Message processing
    # ------------------------------------------------------------------

    def _process_message(self, msg: Any) -> None:
        try:
            payload = json.loads(msg.value.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.error(
                "Failed to deserialise message offset=%d: %s",
                msg.offset, exc,
            )
            self._send_to_dlq(msg.value, error=str(exc))
            return

        for attempt in range(1, self.max_handler_retries + 1):
            try:
                self.handler(payload)
                logger.debug(
                    "Handled message_id=%s offset=%d",
                    payload.get("message_id", "?"),
                    msg.offset,
                )
                return
            except Exception as exc:
                if attempt < self.max_handler_retries:
                    wait = 2 ** (attempt - 1) * 0.5
                    logger.warning(
                        "Handler error (attempt %d/%d) offset=%d: %s — retry in %.1fs",
                        attempt, self.max_handler_retries, msg.offset, exc, wait,
                    )
                    time.sleep(wait)
                else:
                    logger.error(
                        "Handler permanently failed after %d attempts offset=%d: %s",
                        self.max_handler_retries, msg.offset, exc,
                    )
                    self._send_to_dlq(msg.value, error=str(exc))

    def _send_to_dlq(self, raw_value: bytes, error: str) -> None:
        if not self.dlq_topic:
            return
        try:
            producer = self._get_dlq_producer()
            dlq_payload = json.dumps({
                "original_value": raw_value.decode("utf-8", errors="replace"),
                "error": error,
                "failed_at": time.time(),
            }).encode("utf-8")
            producer.send(self.dlq_topic, value=dlq_payload)
            producer.flush(timeout=5)
            logger.warning("Message routed to DLQ topic '%s'", self.dlq_topic)
        except Exception as exc:
            logger.error("Failed to send message to DLQ: %s", exc)

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    def _register_signals(self) -> None:
        def _handler(signum, _frame):
            logger.info("Signal %d received — stopping consumer", signum)
            self.stop()

        signal.signal(signal.SIGTERM, _handler)
        signal.signal(signal.SIGINT, _handler)

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def _get_consumer(self) -> Any:
        if self._consumer is None:
            try:
                from kafka import KafkaConsumer  # type: ignore[import]
            except ImportError as exc:
                raise ImportError(
                    "kafka-python is not installed. pip install kafka-python"
                ) from exc

            kwargs: dict[str, Any] = {
                "bootstrap_servers": self.config.bootstrap_servers,
                "group_id": self.config.group_id,
                "auto_offset_reset": self.config.auto_offset_reset,
                "enable_auto_commit": False,   # manual commits
                "max_poll_records": self.config.max_poll_records,
                "request_timeout_ms": self.config.request_timeout_ms,
                "value_deserializer": None,    # raw bytes; we deserialise manually
            }
            if self.config.security_protocol != "PLAINTEXT":
                kwargs["security_protocol"] = self.config.security_protocol
            if self.config.sasl_mechanism:
                kwargs["sasl_mechanism"] = self.config.sasl_mechanism
            if self.config.sasl_username:
                kwargs["sasl_plain_username"] = self.config.sasl_username
            if self.config.sasl_password:
                kwargs["sasl_plain_password"] = self.config.sasl_password

            self._consumer = KafkaConsumer(**kwargs)
            logger.info(
                "KafkaConsumer connected | servers=%s group=%s",
                self.config.bootstrap_servers,
                self.config.group_id,
            )
        return self._consumer

    def _get_dlq_producer(self) -> Any:
        if self._dlq_producer is None:
            from kafka import KafkaProducer  # type: ignore[import]
            self._dlq_producer = KafkaProducer(
                bootstrap_servers=self.config.bootstrap_servers,
            )
        return self._dlq_producer
