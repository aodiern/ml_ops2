# -*- coding: utf-8 -*-
"""Сценарий обновления модели.

Запускается вручную или по расписанию, только когда /metrics возвращает retrain=true.
Само обучение — тот же src/train.py: новый run в MLflow, новый bundle.
Старый bundle не удаляется, пока новый прогон не запишет файл.
"""

import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.train import main


def main_retrain():
    url = os.environ.get("METRICS_URL", "http://127.0.0.1:8000/metrics")
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            snap = json.loads(response.read().decode("utf-8"))
        print("Сигнал мониторинга:", json.dumps(snap["retrain_reasons"], ensure_ascii=False))
    except Exception as exc:
        print(f"Сервис недоступен ({exc}). Обучение не запускаю: нет сигнала, что порог превышен.")
        return
    if not snap["retrain"]:
        print("Пороги не превышены. Модель не трогаю.")
        return
    main()


if __name__ == "__main__":
    main_retrain()
