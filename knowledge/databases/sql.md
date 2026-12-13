---
title: SQL
technology: SQL
category: databases
documentation_url: https://www.postgresql.org/docs/current/sql.html
language: ru
---

# SQL

## Назначение

SQL (Structured Query Language) — декларативный язык работы с реляционными базами данных. На нём описывают структуру данных, выполняют выборки, изменяют записи и управляют транзакциями и правами доступа.

## Основные концепции

- **DDL** — определение схемы: `CREATE`, `ALTER`, `DROP`.
- **DML** — работа с данными: `SELECT`, `INSERT`, `UPDATE`, `DELETE`.
- **DCL** — права доступа: `GRANT`, `REVOKE`.
- **Отношения**: таблицы, строки, столбцы, первичные и внешние ключи.
- **Соединения**: `INNER JOIN`, `LEFT JOIN`, `RIGHT JOIN`, `FULL JOIN`, `CROSS JOIN`.
- **Агрегация и группировка**: `GROUP BY`, `HAVING`, агрегатные функции.
- **Транзакции и ACID**: атомарность, согласованность, изолированность, долговечность.
- **Индексы и ограничения**: ускоряют поиск и поддерживают целостность.
- **NULL** — отсутствие значения; сравнения с `NULL` требуют `IS NULL`.

## Как работает

SQL-запрос декларативно описывает результат. СУБД разбирает его, строит план выполнения, использует индексы и статистику, затем возвращает строки. За скорость отвечает планировщик, поэтому один и тот же запрос может выполняться по-разному в зависимости от данных и индексов.

## Где применяется

- Транзакционные системы (OLTP): пользователи, заказы, платежи.
- Аналитика и отчётность (OLAP).
- Административные задачи и миграции.
- Проверка данных и построение выборок для приложений.

## Что важно знать разработчику

- Понимать планы запросов и использовать `EXPLAIN`/`EXPLAIN ANALYZE`.
- Проектировать индексы под реальные запросы, а не «на всякий случай».
- Избегать `SELECT *` в продакшене и неявных преобразований типов.
- Использовать параметризованные запросы для защиты от SQL-инъекций.
- Учитывать семантику `NULL`, дубликаты и порядок строк без `ORDER BY`.
- Знать разницу между `WHERE` и `HAVING`, `UNION` и `UNION ALL`.
- Понимать уровни изоляции транзакций и блокировки.

## Вопросы на собеседовании

- Чем `INNER JOIN` отличается от `LEFT JOIN`?
- Чем `WHERE` отличается от `HAVING`?
- Зачем нужны индексы и как они влияют на запись?
- Что такое ACID и уровни изоляции?
- Что делают `GROUP BY`, `DISTINCT` и оконные функции?
- Как найти дубликаты и удалить их?
- Почему `NULL != NULL` и как это обходить?
- Как защититься от SQL-инъекций?

## Практические примеры

```sql
SELECT v.title, COUNT(t.id) AS technology_count
FROM vacancies AS v
LEFT JOIN vacancy_technologies AS vt ON vt.vacancy_id = v.id
LEFT JOIN technologies AS t ON t.id = vt.technology_id
WHERE v.created_at >= CURRENT_DATE - INTERVAL '30 days'
GROUP BY v.id, v.title
HAVING COUNT(t.id) > 0
ORDER BY technology_count DESC
LIMIT 20;
```

```sql
BEGIN;
UPDATE accounts SET balance = balance - 100 WHERE id = 1;
UPDATE accounts SET balance = balance + 100 WHERE id = 2;
COMMIT;
```

## Официальная документация

<https://www.postgresql.org/docs/current/sql.html>
