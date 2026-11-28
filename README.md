# Распознавание овощей по фото

Тестовое задание Magnum, Junior Computer Vision / ML, Трек A.

Классификатор изображений на 6 классов овощей: `Capsicum`, `Carrot`, `Cucumber`, `Potato`, `Raddish`, `Squash`. Данные: [preethi866/vegetable-dataset](https://www.kaggle.com/datasets/preethi866/vegetable-dataset). Модель: ResNet18 с весами ImageNet, дообученная на этих классах.

## Структура репозитория
```
├── predict.py                      # предсказания по папке с фото (CPU, без интернета)
├── requirements.txt                # зависимости для predict.py
├── weights/
│   ├── model.pth                   # веса обученной модели
│   └── classes.json                # порядок классов
├── notebooks/
│   └── magnum-cv-test-task.ipynb   # разбор данных, разбиение, обучение, метрики, Grad-CAM
├── groups.csv                      # группа (сессия съёмки) и фолд для каждого файла
├── oof_probs.csv                   # предсказания модели на отложенных группах
└── report.pdf                      # отчёт
```

Если GitHub не показывает ноутбук, его можно скачать или открыть через [Colab](https://colab.research.google.com/github/kamila0312/magnum-vegetable-classifier/blob/main/notebooks/magnum-cv-test-task.ipynb). Выводы ячеек сохранены в файле.

## Стек
Python, PyTorch, torchvision (ResNet18), Pillow, numpy. В ноутбуке дополнительно pandas, scikit-learn, matplotlib, imagehash, pytorch-grad-cam.

## Версии
Всё обучалось и проверялось в окружении Kaggle:

| Библиотека | Версия |
|---|---|
| Python | 3.13.16 |
| torch | 2.11.0 |
| torchvision | 0.26.0 |
| Pillow | 13.0.0 |
| numpy | 2.1.3 |

В `requirements.txt` указаны минимальные версии (`torch>=2.2` и т. д.), чтобы установка проходила и на другой версии Python. Если нужны ровно те же версии, что при обучении:
```bash
pip install torch==2.11.0 torchvision==0.26.0 Pillow==13.0.0 numpy==2.1.3
```

## Установка и запуск predict.py
```bash
git clone https://github.com/kamila0312/magnum-vegetable-classifier.git
cd magnum-vegetable-classifier
pip install -r requirements.txt
python predict.py --input путь/к/папке_с_фото --output preds.csv
```
Скрипт работает на CPU, не обращается в интернет, пути к весам строит от своего расположения.

Аргументы:
- `--input` — папка с изображениями (.jpg, .jpeg, .png, .bmp, .webp); подпапки тоже просматриваются
- `--output` — путь к выходному csv (недостающие папки создаются)
- `--threshold` — порог уверенности; ответы ниже порога получают метку `unknown` (по умолчанию 0.0, выключен)
- `--batch-size` — размер пакета (по умолчанию 16)

Формат `preds.csv`:
```
filename,label,confidence
IMG_0001.jpg,Carrot,0.93
```
`filename` — имя файла без пути, `label` — один из 6 классов, `confidence` — вероятность выбранного класса (softmax). Нечитаемые файлы получают `unknown` и `0.0`. Если в разных подпапках есть файлы с одинаковыми именами, в csv они будут отдельными строками с одинаковым `filename`.

Для установки без CUDA-библиотек (Linux) можно взять сборку PyTorch для CPU:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install Pillow numpy
```

## Как запустить обучение с нуля
Ноутбук рассчитан на Kaggle:
1. На kaggle.com создать ноутбук и загрузить `notebooks/magnum-cv-test-task.ipynb` (File → Import notebook).
2. Подключить датасет `preethi866/vegetable-dataset` (Add Input).
3. В настройках включить GPU (T4) и Internet (нужен для установки imagehash и grad-cam и загрузки стартовых весов ResNet18).
4. Выполнить Run All.

Результаты (`weights/model.pth`, `weights/classes.json`, `groups.csv`, `oof_probs.csv`) сохраняются в `/kaggle/working`. 

## Конфигурация обучения
| Параметр | Значение |
|---|---|
| Модель | ResNet18, веса ImageNet, последний слой на 6 классов |
| Вход | короткая сторона до 200 px, затем 224×224; поворот по EXIF |
| Эпохи / batch / lr | 6 / 64 / 3e-4 |
| Оптимизатор | AdamW (weight decay 1e-4), косинусное снижение lr |
| Функция потерь | CrossEntropy с весами классов, label smoothing 0.1 |
| Аугментации | RandomResizedCrop, повороты на 0/90/180/270° и до 25°, отражения, ColorJitter, RandomErasing |
| Разбиение | 2 фолда по группам (класс и день съёмки) |
| Seed | 42 |
