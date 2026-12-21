"""Version 6: move Code sessions off retired NVIDIA models, keeping run history."""

import sqlite3


def upgrade(connection: sqlite3.Connection) -> None:
    _ = connection.execute(
        "UPDATE code_sessions "
        "SET model = 'nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b', "
        "revision = revision + 1 "
        "WHERE model IN ('nvidia_nim/nvidia/nemotron-3-super-120b-a12b', "
        "'nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b')"
    )
