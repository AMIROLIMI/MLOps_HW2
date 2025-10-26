# MLOps Homework Project

## Описание проекта
Проект по интеграции MLOps инструментов с использованием Optuna для оптимизации гиперпараметров и MLFlow для трекинга экспериментов.

## Структура проекта
```
├── preprocessing/
│   └── data_preprocessing.py    
├── model/
│   └── model_training.py       
├── utils/
│   └── visualization.py        
├── main.py              
├── deployment_mlflow.py       
├── requirements.txt        
└── README.md               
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
# для Windows 
python -c "import mlflow; from mlflow.server import app; app.run(host='localhost', port=5000)"

```
Откройте http://localhost:5000 в браузере
