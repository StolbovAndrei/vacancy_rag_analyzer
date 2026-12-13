---
title: Kubernetes
technology: Kubernetes
category: devops
documentation_url: https://kubernetes.io/docs/home/
language: ru
---

# Kubernetes

## Назначение

Kubernetes — платформа оркестрации контейнеров. Она автоматизирует развёртывание, масштабирование, обновление и восстановление приложений в кластере. Kubernetes описывает желаемое состояние в декларативных манифестах, а control plane приводит кластер к этому состоянию.

## Основные концепции

- **Pod** — минимальная единица развёртывания, один или несколько контейнеров.
- **Deployment** — управляет репликами Pod'ов и rolling update.
- **Service** — стабильная точка доступа и балансировка между Pod'ами.
- **Ingress** — маршрутизация внешнего HTTP-трафика.
- **ConfigMap и Secret** — конфигурация и чувствительные данные.
- **Namespace** — логическое разделение ресурсов.
- **StatefulSet** — состояние и стабильные имена для Stateful-приложений.
- **Probes** — проверки liveness, readiness и startup.
- **HPA** — горизонтальное автомасштабирование по метрикам.

## Как работает

Control plane состоит из API-сервера, etcd, планировщика и контроллеров. Пользователь применяет манифест через API. Контроллеры сравнивают текущее состояние с желаемым и создают или изменяют ресурсы. Kubelet на узлах запускает контейнеры, а kube-proxy и сетевые плагины обеспечивают связи. Scheduler выбирает узел с учётом ресурсов и ограничений.

## Где применяется

- Production-нагрузки с автоматическим масштабированием.
- Микросервисные платформы.
- CI/CD-окружения и preview-стенды.
- Пакетные задания и очереди.
- Мультитенантные кластеры с namespace-изоляцией.

## Что важно знать разработчику

- Задавать requests и limits для CPU и памяти.
- Настраивать liveness/readiness probes и не путать их.
- Понимать стратегии rollout и отката.
- Использовать ConfigMap/Secret вместо захардкоженных настроек.
- Проектировать stateless-сервисы; состояние выносить в БД или volume.
- Настраивать Service discovery и сетевые политики.
- Следить за логами, метриками и событиями (`kubectl describe`, `logs`).
- Учитывать RBAC и минимальные привилегии.

## Вопросы на собеседовании

- Чем Pod отличается от Deployment?
- Зачем нужны Service и какие типы бывают?
- Чем ConfigMap отличается от Secret?
- Чем liveness probe отличается от readiness probe?
- Как работает rolling update и rollback?
- Как работает HPA?
- Что такое StatefulSet и когда он нужен?
- Как отладить Pod, который не запускается?

## Практические примеры

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vacancy-rag
spec:
  replicas: 2
  selector:
    matchLabels:
      app: vacancy-rag
  template:
    metadata:
      labels:
        app: vacancy-rag
    spec:
      containers:
        - name: app
          image: vacancy-rag:1.0.0
          ports:
            - containerPort: 8000
          resources:
            requests:
              cpu: 100m
              memory: 256Mi
            limits:
              memory: 512Mi
```

```yaml
apiVersion: v1
kind: Service
metadata:
  name: vacancy-rag
spec:
  selector:
    app: vacancy-rag
  ports:
    - port: 80
      targetPort: 8000
```

## Официальная документация

<https://kubernetes.io/docs/home/>
