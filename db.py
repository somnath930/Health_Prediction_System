"""SQLite storage for users, predictions, appointments, prescriptions, orders."""
import datetime as dt
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "health_app.db"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def now() -> dt.datetime:
    return dt.datetime.now(IST).replace(tzinfo=None)


def _ts() -> str:
    return now().isoformat(timespec="seconds")


def _run(sql, args=(), fetch=None, commit=False):
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(sql, args)
        if commit:
            con.commit()
        if fetch == "one":
            r = cur.fetchone()
            return dict(r) if r else None
        if fetch == "all":
            return [dict(r) for r in cur.fetchall()]
        return cur.lastrowid
    finally:
        con.close()


def init():
    stmts = [
        """CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY, name TEXT, phone TEXT UNIQUE,
            plan TEXT DEFAULT 'free', plan_started TEXT, created TEXT)""",
        """CREATE TABLE IF NOT EXISTS predictions(
            id INTEGER PRIMARY KEY, user_id INTEGER, disease TEXT,
            confidence REAL, symptoms TEXT, created TEXT)""",
        """CREATE TABLE IF NOT EXISTS appointments(
            id INTEGER PRIMARY KEY, user_id INTEGER, doctor_id INTEGER,
            date TEXT, slot TEXT, symptoms TEXT, disease TEXT,
            status TEXT DEFAULT 'Booked', notes TEXT, created TEXT)""",
        """CREATE UNIQUE INDEX IF NOT EXISTS ux_slot ON appointments(doctor_id, date, slot)
            WHERE status = 'Booked'""",
        """CREATE TABLE IF NOT EXISTS prescription_items(
            id INTEGER PRIMARY KEY, appointment_id INTEGER,
            medicine TEXT, dosage TEXT, qty INTEGER)""",
        """CREATE TABLE IF NOT EXISTS orders(
            id INTEGER PRIMARY KEY, user_id INTEGER, appointment_id INTEGER UNIQUE,
            address TEXT, phone TEXT, fee REAL, status TEXT DEFAULT 'Placed', created TEXT)""",
    ]
    for s in stmts:
        _run(s, commit=True)


# ---- users / plans ----
def get_or_create_user(name, phone):
    u = _run("SELECT * FROM users WHERE phone=?", (phone,), "one")
    if u:
        return u
    t = _ts()
    _run("INSERT INTO users(name, phone, plan, plan_started, created) VALUES(?,?,?,?,?)",
         (name, phone, "free", t, t), commit=True)
    return _run("SELECT * FROM users WHERE phone=?", (phone,), "one")


def get_user(uid):
    return _run("SELECT * FROM users WHERE id=?", (uid,), "one")


def set_plan(uid, plan):
    _run("UPDATE users SET plan=?, plan_started=? WHERE id=?", (plan, _ts(), uid), commit=True)


# ---- predictions ----
def add_prediction(uid, disease, confidence, symptoms):
    _run("INSERT INTO predictions(user_id,disease,confidence,symptoms,created) VALUES(?,?,?,?,?)",
         (uid, disease, confidence, ", ".join(symptoms), _ts()), commit=True)


def count_predictions(uid, since):
    return _run("SELECT COUNT(*) c FROM predictions WHERE user_id=? AND created>=?",
                (uid, since), "one")["c"]


# ---- appointments ----
def count_appointments(uid, since):
    return _run("SELECT COUNT(*) c FROM appointments WHERE user_id=? AND status!='Cancelled' "
                "AND created>=?", (uid, since), "one")["c"]


def booked_slots(doctor_id, date):
    rows = _run("SELECT slot FROM appointments WHERE doctor_id=? AND date=? AND status='Booked'",
                (doctor_id, date), "all")
    return {r["slot"] for r in rows}


def book(uid, doctor_id, date, slot, symptoms, disease):
    """Returns appointment id, or None if the slot was just taken."""
    try:
        return _run("INSERT INTO appointments(user_id,doctor_id,date,slot,symptoms,disease,"
                    "status,created) VALUES(?,?,?,?,?,?,?,?)",
                    (uid, doctor_id, date, slot, symptoms, disease, "Booked", _ts()), commit=True)
    except sqlite3.IntegrityError:
        return None


def user_appointments(uid):
    return _run("SELECT * FROM appointments WHERE user_id=? ORDER BY date DESC, slot DESC",
                (uid,), "all")


def doctor_appointments(doctor_id):
    return _run("SELECT a.*, u.name patient, u.phone patient_phone FROM appointments a "
                "JOIN users u ON u.id=a.user_id WHERE a.doctor_id=? AND a.status!='Cancelled' "
                "ORDER BY a.date, a.slot", (doctor_id,), "all")


def cancel_appointment(apt_id, uid):
    _run("UPDATE appointments SET status='Cancelled' WHERE id=? AND user_id=? AND status='Booked'",
         (apt_id, uid), commit=True)


def complete_appointment(apt_id, notes, items):
    _run("UPDATE appointments SET status='Completed', notes=? WHERE id=?", (notes, apt_id),
         commit=True)
    _run("DELETE FROM prescription_items WHERE appointment_id=?", (apt_id,), commit=True)
    for med, dose, qty in items:
        _run("INSERT INTO prescription_items(appointment_id,medicine,dosage,qty) VALUES(?,?,?,?)",
             (apt_id, med, dose, qty), commit=True)


def prescription(apt_id):
    return _run("SELECT medicine, dosage, qty FROM prescription_items WHERE appointment_id=?",
                (apt_id,), "all")


# ---- orders ----
ORDER_STEPS = ["Placed", "Packed", "Out for delivery", "Delivered"]


def get_order(apt_id):
    return _run("SELECT * FROM orders WHERE appointment_id=?", (apt_id,), "one")


def place_order(uid, apt_id, address, phone, fee):
    try:
        _run("INSERT INTO orders(user_id,appointment_id,address,phone,fee,status,created) "
             "VALUES(?,?,?,?,?,?,?)", (uid, apt_id, address, phone, fee, "Placed", _ts()),
             commit=True)
        return True
    except sqlite3.IntegrityError:
        return False


def advance_order(order_id):
    o = _run("SELECT status FROM orders WHERE id=?", (order_id,), "one")
    if o and o["status"] in ORDER_STEPS[:-1]:
        nxt = ORDER_STEPS[ORDER_STEPS.index(o["status"]) + 1]
        _run("UPDATE orders SET status=? WHERE id=?", (nxt, order_id), commit=True)
