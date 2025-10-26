# MLOps Homework Project

## Описание проекта
Учебный проект по интеграции MLOps инструментов с использованием Optuna для оптимизации гиперпараметров и MLFlow для трекинга экспериментов.

## Структура проекта
```
├── preprocessing/
│   └── data_preprocessing.py    # Подготовка и обработка данных
├── model/
│   └── model_training.py        # Обучение модели и оптимизация
├── utils/
│   └── visualization.py         # Визуализация и анализ результатов
├── main.py                      # Основной пайплайн
├── deployment_mlflow.py         # Деплой модели в MLFlow Registry
├── requirements.txt             # Зависимости
└── README.md                    # Документация
```

## Установка и запуск

### 1. Установка зависимостей
```bash
pip install -r requirements.txt
```

### 2. Запуск основного эксперимента
```bash
python main.py
```

### 3. Деплой модели в MLFlow Registry
```bash
python deployment_mlflow.py
```

### 4. Просмотр результатов в MLFlow UI
```bash
mlflow ui
```
Откройте http://localhost:5000 в браузере

## Функциональность

### Подготовка данных (preprocessing/)
- Генерация синтетических данных для классификации
- Стандартизация признаков
- Feature engineering (сумма, среднее, максимум групп признаков)
- Разделение на train/test/validation

### Обучение модели (model/)
- XGBoost классификатор
- Оптимизация гиперпараметров с Optuna
- Валидация модели

### Анализ результатов (utils/)
- ROC-кривая
- Confusion Matrix
- Feature Importance
- SHAP анализ
- JSON отчет с метриками

### MLFlow интеграция
- Логирование параметров и метрик
- Сохранение модели и артефактов
- Регистрация модели в Registry
- Теги и описания экспериментов

## Результаты
После запуска будут созданы:
- Папка `mlruns/` с логами MLFlow
- Папка `mlartifacts/` с артефактами
- Графики: roc_curve.png, confusion_matrix.png, feature_importance.png, shap_summary.png
- Отчет: report.json

## Воспроизводимость
Все эксперименты воспроизводимы благодаря фиксированным random_state и сохранению всех параметров в MLFlow.
