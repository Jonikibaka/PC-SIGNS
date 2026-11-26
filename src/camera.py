"""Открытие веб-камеры. Модуль нужно импортировать раньше, чем cv2."""

import os

# Без этой настройки Media Foundation на Windows открывает камеру по 10-20 секунд.
# Её нужно задать до первого импорта cv2.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402


def open_camera(index):
    """Пробует открыть камеру через разные драйверы, пока один не отдаст кадр."""
    if os.name == "nt":
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened() and cap.read()[0]:
            print(f"Камера {index} открыта через {cap.getBackendName()}")
            return cap
        cap.release()

    raise SystemExit(
        f"Камера {index} не открылась. Возможные причины:\n"
        "  - камеру занимает другая программа (Zoom, Teams, Discord, вкладка браузера);\n"
        "  - Windows запрещает доступ: Параметры > Конфиденциальность > Камера >\n"
        "    'Разрешить классическим приложениям доступ к камере';\n"
        "  - камера под другим номером: попробуй --camera 1"
    )
