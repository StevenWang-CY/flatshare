def place(connection, customer, lines, discount=0):
    """Store an order and return its id. `lines` are (item, quantity, price in cents)."""
    cursor = connection.execute(
        "INSERT INTO orders (customer, discount) VALUES (?, ?)", (customer, discount)
    )
    connection.executemany(
        "INSERT INTO lines (order_id, item, quantity, price) VALUES (?, ?, ?, ?)",
        [(cursor.lastrowid, *line) for line in lines],
    )
    return cursor.lastrowid


def total(connection, order):
    """An order's total in cents, with its discount in percent taken off."""
    row = connection.execute(
        "SELECT o.discount, SUM(l.quantity * l.price) AS cents FROM orders o"
        " JOIN lines l ON l.order_id = o.id WHERE o.id = ?",
        (order,),
    ).fetchone()
    return round(row["cents"] * (100 - row["discount"]) / 100)
