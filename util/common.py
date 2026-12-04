from pathlib import Path

from dotenv import find_dotenv, load_dotenv


def get_root() -> Path:
    load_dotenv(find_dotenv())
    root = Path(find_dotenv()).parent

    return root