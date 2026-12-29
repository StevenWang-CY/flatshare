CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT NOT NULL);
CREATE TABLE lines (order_id INTEGER, item TEXT, quantity INTEGER, price INTEGER);
