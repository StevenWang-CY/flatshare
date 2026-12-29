import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "shop.db"
MIGRATIONS = ROOT / "migrations"


def connect(path=PATH):
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def applied(connection):
    connection.execute("CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY)")
    return {row["name"] for row in connection.execute("SELECT name FROM migrations")}


def pending(connection):
    done = applied(connection)
    return [path for path in sorted(MIGRATIONS.glob("*.sql")) if path.name not in done]


def migrate(connection):
    names = []
    for path in pending(connection):
        connection.executescript(path.read_text())
        connection.execute("INSERT INTO migrations VALUES (?)", (path.name,))
        connection.commit()
        names.append(path.name)
    return names
