import sqlite3
import numpy as np
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "faces.db"

class FaceStore:

    def __init__(self):
        self.conn = sqlite3.connect(DB_PATH)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        self.conn.commit()

    def add(self, name, embedding):
        data = np.asarray(
            embedding, dtype=np.float32
        ).tobytes()

        self.conn.execute(
            "INSERT INTO faces (name, embedding) VALUES (?, ?)",
            (name, data)
        )

        self.conn.commit()

    def load(self):
        rows = self.conn.execute(
            "SELECT name, embedding FROM faces"
        ).fetchall()

        return [
            (name, np.frombuffer(data, dtype=np.float32))
            for name, data in rows
        ]

    def delete(self, name):
        result = self.conn.execute(
            "DELETE FROM faces WHERE name = ?",
            (name,)
        )

        self.conn.commit()
        return result.rowcount

    def close(self):
        self.conn.close()
