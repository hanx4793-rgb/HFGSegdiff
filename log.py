import logging
from pathlib import Path


class Singleton(type):
    _instance = None
    def __call__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__call__(*args, **kwargs)
        return cls._instance


class Logger(metaclass=Singleton):
    def __init__(self, filename="log", dir=".", name="main_logger"):
        Path(dir).mkdir(parents=True, exist_ok=True)
        log_path = Path(dir) / f"{filename}.log"

        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)

        # File logger
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fmt = "%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
        fh.setFormatter(logging.Formatter(fmt))

        # Console logger
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(message)s"))

        logger.addHandler(fh)
        logger.addHandler(sh)

        self._logger = logger

    def get_logger(self):
        return self._logger


def get_logger(filename="log", dir="."):
    return Logger(filename=filename, dir=dir).get_logger()
