---
title: Apache Kafka
technology: Apache Kafka
category: infrastructure
documentation_url: https://kafka.apache.org/documentation/
language: ru
---

# Apache Kafka

## Назначение

Apache Kafka — распределённая платформа потоковой передачи событий. Она принимает, хранит и доставляет потоки записей между производителями и потребителями с высокой пропускной способностью и горизонтальным масштабированием.

## Основные концепции

- **Topic** — логический поток событий.
- **Partition** — упорядоченное, неизменяемое дописываемое хранилище внутри topic.
- **Offset** — позиция записи в partition.
- **Producer** — публикует записи.
- **Consumer** и **consumer group** — читают записи и делят partitions между собой.
- **Broker** — сервер Kafka; кластер состоит из нескольких broker'ов.
- **Replication** — копии partitions на разных broker'ах.
- **Retention** — срок или размер хранения событий.
- **Key** — определяет partition и порядок связанных событий.

## Как работает

Producer отправляет записи в partition topic'а. Каждая partition — append-only лог с монотонными offset'ами. Записи реплицируются на несколько broker'ов. Consumer group распределяет partitions между участниками; каждый partition читает только один consumer группы в момент времени. Потребители хранят свои offset'ы и могут перечитывать историю в пределах retention.

## Где применяется

- Event-driven архитектура и интеграция сервисов.
- Передача логов и метрик.
- Обработка потоков данных в реальном времени.
- Очереди событий между producer и consumer.
- Change Data Capture и синхронизация систем.

## Что важно знать разработчику

- Порядок гарантирован только внутри partition; выбирайте key осознанно.
- Понимать семантику доставки: at-most-once, at-least-once, exactly-once.
- Проектировать consumer'ы идемпотентными.
- Следить за lag потребителей и балансировкой partitions.
- Учитывать retention, размер сообщений и сжатие.
- Управлять схемами событий и их совместимостью.
- Не использовать Kafka как обычную транзакционную БД.
- Планировать ёмкость и репликацию.

## Вопросы на собеседовании

- Чем Kafka отличается от RabbitMQ?
- Зачем нужны partitions и как они влияют на порядок?
- Как работает consumer group?
- Какие гарантии доставки бывают?
- Что такое consumer lag?
- Как выбрать ключ сообщения?
- Что произойдёт при падении consumer'а?
- Почему Kafka хранит события, а не удаляет их сразу?

## Практические примеры

```bash
kafka-topics.sh --create \
  --topic vacancy-events \
  --bootstrap-server localhost:9092 \
  --partitions 3 \
  --replication-factor 1
```

```bash
kafka-console-producer.sh \
  --topic vacancy-events \
  --bootstrap-server localhost:9092
```

```bash
kafka-console-consumer.sh \
  --topic vacancy-events \
  --bootstrap-server localhost:9092 \
  --from-beginning
```

## Официальная документация

<https://kafka.apache.org/documentation/>
