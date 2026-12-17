# Прогноз категории недосыпа

Учебный проект: модель из первой работы вынесена в сервис. Цель — `sleep_debt_category` (No Debt, Mild, Moderate, Severe). В сервисе заморожен ансамбль: мягкое голосование случайного леса и HistGradientBoosting.

Файлов много, потому что это не один скрипт, а несколько слоёв. Каждый слой хранит свои маленькие служебные файлы.

| Слой | Зачем | Файлы |
|---|---|---|
| Отчёт | что сделано и какие цифры получились | `Отчет.ipynb` — сравнение моделей, `Отчет_MLOps.ipynb` — сервис |
| Данные | сам датасет и указатель DVC на него | `archive/sleep_debt_screen_time.csv`, `archive/sleep_debt_screen_time.csv.dvc`, `archive/.gitignore` |
| Обучение | повторяемый прогон | `src/train.py`, `src/preprocess.py`, `ml_sampling.py`, `dvc.yaml`, `dvc.lock` |
| Эксперимент | параметры и метрики прогона | `mlflow.db` |
| Модель | чтобы сервис стартовал без нового обучения | `models/service_bundle.joblib`, `models/final_metrics.json`. `models/model.joblib` и `models/metrics.json` — то, что сохранил первый ноутбук |
| Сервис | предсказание, логи, переобучение | `src/service.py`, `src/monitor.py`, `src/retrain.py` |
| Контейнер | тот же сервис в Docker | `Dockerfile`, `docker-compose.yml`, `requirements-service.txt` |
| Служебное | чтобы git не тащил кэш | `.gitignore`, `.dvcignore`, `.dvc/`, `models/.gitignore` |

`requirements.txt` нужен, чтобы обучать и смотреть MLflow на своей машине. В образ контейнера он не входит: там только `requirements-service.txt`.

## Как запустить

Из корня репозитория:

```text
pip install -r requirements.txt
dvc repro
mlflow ui --backend-store-uri sqlite:///mlflow.db
python -m uvicorn src.service:app --host 127.0.0.1 --port 8000
```

Контейнер:

```text
docker compose up --build
```

Сервис: `GET /health`, `POST /predict`, `POST /feedback`, `GET /metrics`, `GET /dashboard`.

`python src/retrain.py` запускает обучение только если `/metrics` вернул `retrain: true`.
