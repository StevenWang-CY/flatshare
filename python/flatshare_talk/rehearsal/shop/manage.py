import sys

from shop import db

connection = db.connect()
match sys.argv[1:]:
    case ["migrate"]:
        print("applied:", ", ".join(db.migrate(connection)) or "nothing")
    case ["status"]:
        print("applied:", ", ".join(sorted(db.applied(connection))) or "none")
        print("pending:", ", ".join(path.name for path in db.pending(connection)) or "none")
    case _:
        sys.exit("usage: manage.py migrate | status")
