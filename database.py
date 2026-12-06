"""
database.py
-----------
Everything that touches the SQLite database lives here.

Design rule: these functions are DETERMINISTIC. Given the same input they always do
the same thing. The AI (Gemini) never writes to the database directly; it only gives
advice, and our plain Python code decides what to save. That is how real production
agents stay safe.

Run `python database.py` to (re)create orders.db with fresh test data.
"""

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

# Store orders.db next to this file, no matter where you run Python from.
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orders.db")

# The only statuses an order is allowed to have. Guards against typos.
VALID_STATUSES = {
    "PENDING",               # just arrived, not looked at yet
    "AUTO_APPROVED",         # agent judged it low risk and approved it
    "PENDING_HUMAN_REVIEW",  # agent judged it risky and handed it to a human
    "APPROVED_BY_HUMAN",     # human looked and said OK
    "REJECTED_BY_HUMAN",     # human looked and said no
}


@contextmanager
def db():
    """
    Open a connection, hand it to the caller, then ALWAYS commit/rollback and close.
    Usage:  with db() as conn:  conn.execute(...)
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # lets us read columns by name: row["pincode"]
    try:
        yield conn
        conn.commit()      # save changes if nothing went wrong
    except Exception:
        conn.rollback()    # undo half-finished changes if something broke
        raise
    finally:
        conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Setup + test data
# --------------------------------------------------------------------------- #
def init_db(reset: bool = False) -> None:
    """
    Create tables if they don't exist and insert test data if the DB is empty.
    reset=True wipes everything first (handy for repeating demos).
    """
    with db() as conn:
        if reset:
            conn.executescript(
                "DROP TABLE IF EXISTS flags;"
                "DROP TABLE IF EXISTS orders;"
                "DROP TABLE IF EXISTS customers;"
            )

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS customers (
                customer_id   TEXT PRIMARY KEY,
                name          TEXT NOT NULL,
                email         TEXT,
                total_orders  INTEGER NOT NULL DEFAULT 0,
                past_returns  INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS orders (
                order_id        TEXT PRIMARY KEY,
                customer_id     TEXT NOT NULL REFERENCES customers(customer_id),
                address_line    TEXT,
                city            TEXT,
                pincode         TEXT,            -- NULL means "missing"
                order_value     REAL NOT NULL,   -- in INR
                payment_method  TEXT NOT NULL,   -- 'COD' or 'PREPAID'
                status          TEXT NOT NULL DEFAULT 'PENDING',
                notes           TEXT,
                updated_at      TEXT
            );

            CREATE TABLE IF NOT EXISTS flags (
                flag_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id    TEXT NOT NULL REFERENCES orders(order_id),
                reason      TEXT NOT NULL,
                risk_score  INTEGER,
                created_at  TEXT NOT NULL,
                resolved    INTEGER NOT NULL DEFAULT 0,   -- 0 = open, 1 = closed
                resolution  TEXT
            );
            """
        )

        already_seeded = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] > 0
        if already_seeded:
            return

        # (customer_id, name, email, total_orders, past_returns)
        customers = [
            ("C001", "Rahul Sharma", "rahul@example.com", 12, 0),  # loyal, no returns
            ("C002", "Priya Nair",   "priya@example.com",   5, 0),  # fine customer
            ("C003", "Vikram Singh", "vikram@example.com", 10, 6),  # 60% return rate!
            ("C004", "Ananya Gupta", "ananya@example.com",  0, 0),  # brand new
            ("C005", "Mohit Verma",  "mohit@example.com",   7, 1),  # fine customer
        ]
        conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)

        # (order_id, customer_id, address_line, city, pincode, value, payment)
        orders = [
            # HAPPY PATH: prepaid, valid pincode, loyal customer
            ("ORD-1001", "C001", "21 Beach Road",          "Panaji",    "403001", 2499,  "PREPAID"),
            # EXCEPTION: pincode is missing -> cannot ship
            ("ORD-1002", "C002", "12 MG Road, Indiranagar", "Bengaluru", None,     3200,  "PREPAID"),
            # EXCEPTION: customer returns most orders, big COD order
            ("ORD-1003", "C003", "5 Hazratganj",           "Lucknow",   "226001", 18999, "COD"),
            # HAPPY PATH: small COD order, healthy customer
            ("ORD-1004", "C005", "88 FC Road",             "Pune",      "411001", 899,   "COD"),
            # EXCEPTION: invalid pincode + new customer + big COD order
            ("ORD-1005", "C004", "17 Connaught Place",     "Delhi",     "1100",  24500, "COD"),
        ]
        conn.executemany(
            "INSERT INTO orders (order_id, customer_id, address_line, city, pincode,"
            " order_value, payment_method, updated_at) VALUES (?,?,?,?,?,?,?,?)",
            [o + (_now(),) for o in orders],
        )


# --------------------------------------------------------------------------- #
# Deterministic helper functions (the agent's "tools")
# --------------------------------------------------------------------------- #
def get_order_details(order_id: str) -> dict | None:
    """Return one order joined with its customer's history, or None if not found."""
    with db() as conn:
        row = conn.execute(
            """
            SELECT o.*, c.name AS customer_name, c.email,
                   c.total_orders, c.past_returns
            FROM orders o
            JOIN customers c ON c.customer_id = o.customer_id
            WHERE o.order_id = ?
            """,
            (order_id,),
        ).fetchone()

    if row is None:
        return None

    order = dict(row)  # sqlite3.Row -> normal dict
    # Derived field: what fraction of this customer's past orders were returned?
    order["return_rate"] = (
        round(order["past_returns"] / order["total_orders"], 2)
        if order["total_orders"] > 0
        else 0.0
    )
    return order


def update_order_status(order_id: str, new_status: str, note: str | None = None) -> bool:
    """Change an order's status. Returns True if an order was updated."""
    if new_status not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'. Allowed: {sorted(VALID_STATUSES)}")
    with db() as conn:
        cur = conn.execute(
            "UPDATE orders SET status = ?, notes = ?, updated_at = ? WHERE order_id = ?",
            (new_status, note, _now(), order_id),
        )
        return cur.rowcount > 0


def flag_for_human(order_id: str, reason: str, risk_score: int) -> int:
    """
    Put an order into the human review queue.
    Creates a row in `flags` and sets the order to PENDING_HUMAN_REVIEW.
    Returns the new flag_id.
    """
    with db() as conn:
        cur = conn.execute(
            "INSERT INTO flags (order_id, reason, risk_score, created_at) VALUES (?,?,?,?)",
            (order_id, reason, risk_score, _now()),
        )
        conn.execute(
            "UPDATE orders SET status = 'PENDING_HUMAN_REVIEW', notes = ?, updated_at = ?"
            " WHERE order_id = ?",
            (reason, _now(), order_id),
        )
        return cur.lastrowid


def list_open_flags() -> list[dict]:
    """All unresolved flags: this is the human reviewer's to-do list."""
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM flags WHERE resolved = 0 ORDER BY risk_score DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def resolve_flag(flag_id: int, decision: str, reviewer_note: str = "") -> dict | None:
    """
    A human closes a flag. decision is 'approve' or 'reject'.
    Updates both the flag and the order. Returns the flag, or None if not found/already closed.
    """
    if decision not in ("approve", "reject"):
        raise ValueError("decision must be 'approve' or 'reject'")

    with db() as conn:
        flag = conn.execute(
            "SELECT * FROM flags WHERE flag_id = ? AND resolved = 0", (flag_id,)
        ).fetchone()
        if flag is None:
            return None

        new_status = "APPROVED_BY_HUMAN" if decision == "approve" else "REJECTED_BY_HUMAN"
        conn.execute(
            "UPDATE flags SET resolved = 1, resolution = ? WHERE flag_id = ?",
            (f"{decision}: {reviewer_note}".strip(), flag_id),
        )
        conn.execute(
            "UPDATE orders SET status = ?, notes = ?, updated_at = ? WHERE order_id = ?",
            (new_status, reviewer_note, _now(), flag["order_id"]),
        )
        return dict(flag)


if __name__ == "__main__":
    init_db(reset=True)
    print(f"Database created at {DB_PATH}")
    for oid in ("ORD-1001", "ORD-1002", "ORD-1003", "ORD-1004", "ORD-1005"):
        o = get_order_details(oid)
        print(f"{oid}: {o['customer_name']:<13} pincode={o['pincode']!s:<7} "
              f"{o['payment_method']:<8} Rs.{o['order_value']:<8} return_rate={o['return_rate']}")
