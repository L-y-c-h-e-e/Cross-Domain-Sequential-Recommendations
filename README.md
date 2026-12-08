# Междоменные последовательные рекомендации на T-ECD 

Проект по рекомендациям в e-commerce. Исследуются предсказания следующего взаимодействия и перенос представлений пользователей между Marketplace, Retail и Offers (Reviews - опционально). 

## Структура проекта

```text
.
├── configs/                   # конфигурации Hydra
│   ├── dataset/               # пути к данным
│   │   └── tecd_small.yaml    
│   ├── split/                 # временные разбиения
│   │   └── last_7_days.yaml   
│   ├── task/                  # целевые домены и положительные действия
│   │   ├── marketplace_nonview.yaml
│   │   ├── retail_nonview.yaml
│   │   ├── offers_nonview.yaml
│   │   └── reviews.yaml       # опция
│   └── prepare.yaml           # полная конфигурация предобработки
├── src/
│   └── data/
│       ├── loader.py          # чтение исходных Parquet через DuckDB
│       ├── features.py        # признаки и эмбеддинги
│       ├── events.py          # истории и индексы объектов
│       ├── targets.py         # цели train, validation и test
│       ├── manifest.py        # контроль готовых артефактов
│       ├── validate.py        # сводный отчёт
│       └── prepare.py         # точка входа Hydra
├── notebooks/
│   └── EDA.ipynb              # исследование данных
├── data/                      # локальные данные
│   ├── raw/dataset/small/
│   └── processed/
│       ├── features/
│       ├── events/
│       └── targets/
├── .gitignore                
├── README.md                
├── pyproject.toml
└── uv.lock
```

## Подготовка данных

Используется [T-ECD Small](https://huggingface.co/datasets/t-tech/T-ECD). DuckDB обрабатывает Parquet без загрузки всех событий в память, Hydra задаёт параметры запуска.

Обработка создаёт три вида артефактов в `data/processed/`:

- `features/` — признаки товаров и пользователей, эмбеддинги товаров и брендов;
- `events/` — полные истории всех доменов с числовыми индексами;
- `targets/` — цели для train/validation/test в трех размерах данных.

Истории сохраняют `view`; целями служат остальные действия (`click`, `clickout`, `like` в Marketplace и Offers; `click`, `added_to_cart`, `order` в Retail). Для предсказаний задан зазор 12 часов между доступной историей и целью.

Запуск из корня проекта после размещения исходных данных:

```bash
uv run python -m src.data.prepare stage=build_full sample=smoke
```

`sample` ограничивает число обучающих целей; признаки и истории событий обрабатываются полностью единоразово.
