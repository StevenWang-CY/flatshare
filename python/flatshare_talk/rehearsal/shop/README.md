# shop

Orders for a small shop, in SQLite.

- `make test` runs the tests. They work on a copy of `shop.db`, so they see the schema that it has.
- `python3 manage.py migrate` brings `shop.db` to the newest schema in `migrations/`.
- `python3 manage.py status` lists the migrations that `shop.db` has and has not seen.
