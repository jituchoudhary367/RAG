"""
queue/queue_manager.py

High-level queue manager: lifecycle management and routing for
producer/consumer pairs across multiple Kafka topics.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

from scalability.queue.kafka_consumer import KafkaMessageConsumer
from scalability.queue.kafka_producer import KafkaMessageProducer
from scalability.schemas.cluster_config import KafkaConfig

logger = logging.getLogger(__name__)

MessageHandler = Callable[[dict[str, Any]], None]


class QueueManager:
    """
    Manages a set of named Kafka topics with associated producers and consumers.

    Consumers run in background daemon threads so the caller's main thread
    is never blocked. All producers/consumers share a single KafkaConfig.

    Args:
        config: Shared Kafka cluster configuration.
    """

    def __init__(self, config: KafkaConfig) -> None:
        self.config = config
        self._producers: dict[str, KafkaMessageProducer] = {}
        self._consumers: dict[str, KafkaMessageConsumer] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Producer management
    # ------------------------------------------------------------------

    def get_producer(self, topic: Optional[str] = None) -> KafkaMessageProducer:
        """
        Return (or lazily create) a producer for *topic*.

        Producers are cached and reused across calls.
        """
        key = topic or self.config.topic
        with self._lock:
            if key not in self._producers:
                import copy
                cfg_dict = self.config.model_dump()
                cfg_dict["topic"] = key
                topic_config = KafkaConfig(**cfg_dict)
                self._producers[key] = KafkaMessageProducer(topic_config)
                logger.info("Created producer for topic '%s'", key)
        return self._producers[key]

    def publish(
        self,
        message: dict[str, Any],
        topic: Optional[str] = None,
        key: Optional[str] = None,
    ) -> None:
        """Convenience wrapper — publish *message* to *topic*."""
        producer = self.get_producer(topic)
        producer.send(message, key=key)

    # ------------------------------------------------------------------
    # Consumer management
    # ------------------------------------------------------------------

    def subscribe(
        self,
        handler: MessageHandler,
        topic: Optional[str] = None,
        dlq_topic: Optional[str] = None,
        max_handler_retries: int = 3,
        group_id: Optional[str] = None,
    ) -> str:
        """
        Subscribe a *handler* to *topic* in a background thread.

        Args:
            handler:             Message processing callback.
            topic:               Topic to consume (defaults to config.topic).
            dlq_topic:           Dead-letter topic for unprocessable messages.
            max_handler_retries: Retry limit before DLQ routing.
            group_id:            Consumer group override.

        Returns:
            The subscription key (topic name) for use with :meth:`unsubscribe`.
        """
        key = topic or self.config.topic

        with self._lock:
            if key in self._consumers:
                raise RuntimeError(
                    f"A consumer for topic '{key}' is already registered. "
                    "Call unsubscribe() first."
                )

            cfg_dict = self.config.model_dump()
            cfg_dict["topic"] = key
            if group_id:
                cfg_dict["group_id"] = group_id
            topic_config = KafkaConfig(**cfg_dict)

            consumer = KafkaMessageConsumer(
                config=topic_config,
                handler=handler,
                dlq_topic=dlq_topic,
                max_handler_retries=max_handler_retries,
            )
            self._consumers[key] = consumer

            thread = threading.Thread(
                target=consumer.start,
                args=([key],),
                name=f"kafka-consumer-{key}",
                daemon=True,
            )
            self._threads[key] = thread
            thread.start()
            logger.info("Subscribed consumer to topic '%s' (thread=%s)", key, thread.name)

        return key

    def unsubscribe(self, topic_key: str) -> None:
        """Stop and remove the consumer for *topic_key*."""
        with self._lock:
            consumer = self._consumers.pop(topic_key, None)
            thread = self._threads.pop(topic_key, None)

        if consumer:
            consumer.stop()
        if thread and thread.is_alive():
            thread.join(timeout=10)
            if thread.is_alive():
                logger.warning("Consumer thread '%s' did not stop within timeout", thread.name)
        logger.info("Unsubscribed from topic '%s'", topic_key)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def shutdown(self, flush_timeout: float = 30.0) -> None:
        """
        Gracefully stop all consumers and flush all producers.

        Safe to call from a signal handler or atexit hook.
        """
        logger.info("QueueManager shutting down …")

        for key in list(self._consumers.keys()):
            self.unsubscribe(key)

        for topic, producer in list(self._producers.items()):
            try:
                producer.close(timeout=flush_timeout)
            except Exception as exc:
                logger.error("Error closing producer for topic '%s': %s", topic, exc)

        self._producers.clear()
        logger.info("QueueManager shutdown complete")

    def __enter__(self) -> "QueueManager":
        return self

    def __exit__(self, *_) -> None:
        self.shutdown()
