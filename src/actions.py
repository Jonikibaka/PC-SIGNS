"""Действия в системе: клавиши, мышь, прокрутка.

SystemActions действительно нажимает клавиши и двигает мышь.
DryRunActions только записывает, что было бы сделано: для проверки без риска.
"""

import ctypes
import os

COMMAND_NAMES = {
    "play_pause": "пауза/воспроизведение",
    "volume_up": "громкость +",
    "volume_down": "громкость -",
    "mute": "звук вкл/выкл",
    "next_slide": "следующий слайд",
    "prev_slide": "предыдущий слайд",
}


def screen_size():
    """Размер основного экрана в настоящих пикселях, без учёта масштабирования Windows."""
    if os.name == "nt":
        try:
            # Иначе при масштабировании 125% Windows отдаёт уменьшенный размер,
            # и курсор не дотягивается до края экрана
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()
        return ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    import tkinter
    root = tkinter.Tk()
    size = root.winfo_screenwidth(), root.winfo_screenheight()
    root.destroy()
    return size


class SystemActions:
    def __init__(self):
        from pynput.keyboard import Controller as Keyboard, Key
        from pynput.mouse import Button, Controller as Mouse

        self.keyboard, self.mouse = Keyboard(), Mouse()
        self.button, self.right_button = Button.left, Button.right
        self.keys = {
            "play_pause": Key.media_play_pause,
            "volume_up": Key.media_volume_up,
            "volume_down": Key.media_volume_down,
            "mute": Key.media_volume_mute,
            "next_slide": Key.right,
            "prev_slide": Key.left,
        }
        self.pressed = False

    def command(self, name):
        key = self.keys[name]
        self.keyboard.press(key)
        self.keyboard.release(key)

    def move(self, x, y):
        self.mouse.position = (int(x), int(y))

    def current_position(self):
        """Где сейчас курсор: с этого места продолжает относительный режим."""
        return self.mouse.position

    def mouse_down(self):
        self.mouse.press(self.button)
        self.pressed = True

    def mouse_up(self):
        self.mouse.release(self.button)
        self.pressed = False

    def click(self):
        self.mouse.click(self.button)

    def right_click(self):
        self.mouse.click(self.right_button)

    def scroll(self, ticks):
        self.mouse.scroll(0, ticks)

    def release_all(self):
        """Отпустить кнопку мыши, если она осталась зажатой (например, при выходе)."""
        if self.pressed:
            self.mouse_up()


class DryRunActions:
    """Ничего не делает в системе, только запоминает и печатает действия."""

    def __init__(self, verbose=True):
        self.log = []
        self.verbose = verbose
        self.pressed = False
        self.position = None

    def _record(self, *entry):
        self.log.append(entry)
        if self.verbose and entry[0] != "move":
            print("  [тест]", *entry)

    def command(self, name):
        self._record("command", name)

    def move(self, x, y):
        self.position = (int(x), int(y))
        self._record("move", int(x), int(y))

    def current_position(self):
        return self.position

    def mouse_down(self):
        self.pressed = True
        self._record("mouse_down")

    def mouse_up(self):
        self.pressed = False
        self._record("mouse_up")

    def click(self):
        self._record("click")

    def right_click(self):
        self._record("right_click")

    def scroll(self, ticks):
        self._record("scroll", ticks)

    def release_all(self):
        if self.pressed:
            self.mouse_up()
