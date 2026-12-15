import datetime as dt
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

import db
import facilities
from rules import DISEASE_INFO, PLANS
from train_model import load_or_train

st.set_page_config(page_title="Health Predictor", page_icon="🏥", layout="wide")
db.init()


@st.cache_resource(show_spinner="Loading AI model...")
def get_model():
    return load_or_train()


@st.cache_data
def get_doctors():
    return pd.read_csv(Path(__file__).parent / "data" / "doctors.csv")


model, symptoms = get_model()
doctors = get_doctors()
pretty = lambda s: s.replace("_", " ").title()


def doctor_pin():
    try:
        return str(st.secrets["DOCTOR_PIN"])
    except Exception:
        return os.environ.get("DOCTOR_PIN", "doctor123")


def free_slots(doc, day):
    """Free appointment slots for a doctor on a date (past times and booked slots removed)."""
    if day.strftime("%a") not in doc["days"].split(","):
        return []
    cur = dt.datetime.combine(day, dt.time.fromisoformat(doc["start"]))
    end = dt.datetime.combine(day, dt.time.fromisoformat(doc["end"]))
    step = dt.timedelta(minutes=int(doc["slot_min"]))
    taken = db.booked_slots(int(doc["id"]), day.isoformat())
    out = []
    while cur + step <= end:
        label = cur.strftime("%H:%M")
        if label not in taken and cur > db.now():
            out.append(label)
        cur += step
    return out


def to12(hhmm):
    return dt.datetime.strptime(hhmm, "%H:%M").strftime("%I:%M %p")


# ------------------------------------------------------------------ sidebar
st.title("🏥 Health Prediction System (AI/ML)")
st.caption("Symptom-based prediction → nearby care → doctor appointment → medicine delivery")

user = db.get_user(st.session_state["user_id"]) if st.session_state.get("user_id") else None

with st.sidebar:
    st.header("👤 Patient profile")
    if user is None:
        with st.form("signin"):
            name = st.text_input("Full name")
            phone = st.text_input("Mobile number (10 digits)")
            go = st.form_submit_button("Sign in / Register", type="primary")
        if go:
            if not name.strip() or not re.fullmatch(r"\d{10}", phone.strip()):
                st.error("Enter your name and a 10-digit mobile number.")
            else:
                st.session_state["user_id"] = db.get_or_create_user(name.strip(), phone.strip())["id"]
                st.rerun()
        st.caption("Demo sign-in: no password. A real deployment would use OTP login.")
    else:
        plan = PLANS[user["plan"]]
        n_pred = db.count_predictions(user["id"], user["plan_started"])
        n_apt = db.count_appointments(user["id"], user["plan_started"])
        st.write(f"**{user['name']}**  \n📱 {user['phone']}")
        st.write(f"Plan: **{plan['label']}**")
        st.caption("Predictions used: " + (f"{n_pred}/{plan['predictions']}" if plan["predictions"] else f"{n_pred} (unlimited)"))
        st.caption("Appointments used: " + (f"{n_apt}/{plan['appointments']}" if plan["appointments"] else f"{n_apt} (unlimited)"))
        if st.button("Sign out"):
            for k in ("user_id", "last_result", "loc", "facility_results"):
                st.session_state.pop(k, None)
            st.rerun()

tab_pred, tab_fac, tab_apt, tab_med, tab_plan, tab_doc = st.tabs(
    ["🔍 Predict", "📍 Nearby Facilities", "📅 Appointments", "💊 Medicine Delivery",
     "⭐ Plans", "🩺 Doctor Portal (demo)"])

# Doctor portal needs no patient sign-in, so it is rendered before the sign-in gate.
with tab_doc:
    st.subheader("Doctor Portal (demo)")
    st.caption("Doctors view booked patients, record advice and prescribe medicines. "
               "Demo access code is set by the project team (see README).")
    pin = st.text_input("Doctor access code", type="password", key="doc_pin")
    if pin and pin != doctor_pin():
        st.error("Wrong access code.")
    elif pin:
        doc_label = {int(r.id): f"{r['name']} - {r.specialty} ({r.area})" for _, r in doctors.iterrows()}
        did = st.selectbox("I am", list(doc_label), format_func=doc_label.get)
        apts = db.doctor_appointments(did)
        if not apts:
            st.info("No appointments booked with you yet.")
        for a in apts:
            with st.expander(f"#{a['id']} • {a['date']} {to12(a['slot'])} • {a['patient']} • {a['status']}"):
                st.write(f"**Patient:** {a['patient']} ({a['patient_phone']})")
                st.write(f"**Reported symptoms:** {a['symptoms'] or '-'}")
                st.write(f"**AI predicted:** {a['disease'] or '-'}")
                if a["status"] == "Booked":
                    with st.form(f"rx_{a['id']}"):
                        notes = st.text_area("Doctor's advice / diagnosis")
                        meds = st.text_area("Medicines - one per line:  name | dosage | quantity",
                                            placeholder="Paracetamol 500mg | 1 tablet twice daily | 10")
                        done = st.form_submit_button("Complete consultation & save prescription")
                    if done:
                        items = []
                        for line in meds.splitlines():
                            parts = [p.strip() for p in line.split("|")]
                            if parts and parts[0]:
                                qty = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 1
                                items.append((parts[0], parts[1] if len(parts) > 1 else "", qty))
                        db.complete_appointment(a["id"], notes.strip(), items)
                        st.success("Consultation completed. The patient can now order the medicines.")
                        st.rerun()
                else:
                    st.write(f"**Advice:** {a['notes'] or '-'}")
                    rx = db.prescription(a["id"])
                    if rx:
                        st.dataframe(pd.DataFrame(rx), hide_index=True)

# ------------------------------------------------------------------ patient tabs
if user is None:
    for t in (tab_pred, tab_fac, tab_apt, tab_med, tab_plan):
        with t:
            st.info("👈 Please sign in from the sidebar to continue.")
    st.stop()

plan = PLANS[user["plan"]]
n_pred = db.count_predictions(user["id"], user["plan_started"])
n_apt = db.count_appointments(user["id"], user["plan_started"])
pred_locked = plan["predictions"] is not None and n_pred >= plan["predictions"]
apt_locked = plan["appointments"] is not None and n_apt >= plan["appointments"]
last = st.session_state.get("last_result")

# ---- 1. Predict
with tab_pred:
    st.markdown("Select your symptoms below to get a preliminary assessment.")
    chosen = st.multiselect("Symptoms (type to search):", symptoms, format_func=pretty)
    if pred_locked:
        st.warning(f"🔒 You have used all {plan['predictions']} free predictions. "
                   "Subscribe in the **⭐ Plans** tab to continue.")
    if st.button("Predict Disease", type="primary", disabled=pred_locked):
        if not chosen:
            st.warning("Please select at least one symptom.")
        else:
            vec = pd.DataFrame([[1 if s in chosen else 0 for s in symptoms]], columns=symptoms)
            proba = model.predict_proba(vec)[0]
            top = proba.argsort()[::-1][:3]
            res = {"symptoms": chosen,
                   "top": [(model.classes_[i], float(proba[i] * 100)) for i in top]}
            db.add_prediction(user["id"], res["top"][0][0], res["top"][0][1], chosen)
            st.session_state["last_result"] = res
            st.rerun()

    if last:
        disease, conf = last["top"][0]
        severity, specialty = DISEASE_INFO.get(disease, ("moderate", "General Physician"))
        st.divider()
        st.subheader("📊 Prediction Report")
        st.write(f"**Predicted condition:** {disease}")
        st.write(f"**AI confidence:** {conf:.1f}%")
        st.progress(int(conf))
        if conf < 50:
            st.caption("⚠️ Low confidence - results may be inaccurate. Add or check your symptoms.")
        if len(last["top"]) > 1:
            st.caption("Other possibilities: " + ", ".join(f"{d} ({p:.0f}%)" for d, p in last["top"][1:]))
        st.write(f"**Suggested specialist:** {specialty}")
        if severity == "high":
            st.error("🚨 SEVERITY: HIGH - go to a hospital. If it is an emergency call 112 now.")
            st.markdown("This condition needs advanced facilities. Use **📍 Nearby Facilities** to find a hospital.")
        elif severity == "low":
            st.success("🟢 SEVERITY: LOW - a local clinic / Primary Health Centre is usually enough.")
        else:
            st.warning("⚠️ SEVERITY: MODERATE - consult a physician soon.")
        st.info("Next steps: find care in **📍 Nearby Facilities**, then book a doctor in **📅 Appointments**.")
        st.caption("ℹ️ Disclaimer: AI prototype for education. It is not a medical diagnosis - consult a doctor.")

# ---- 2. Nearby facilities
with tab_fac:
    st.subheader("📍 Nearby medical facilities")
    default_kinds = ["Hospital"] if (last and DISEASE_INFO.get(last["top"][0][0], ("",))[0] == "high") \
        else ["Hospital", "Clinic", "Pharmacy"]
    c1, c2 = st.columns([3, 1])
    place = c1.text_input("Your area / city / PIN code", placeholder="e.g. Salt Lake, Kolkata")
    radius = c2.slider("Radius (km)", 1, 20, 5)
    kinds = st.multiselect("Show", list(facilities.KINDS), default=default_kinds)
    if st.button("Find facilities", type="primary"):
        if not place.strip() or not kinds:
            st.warning("Enter a location and choose at least one type.")
        else:
            with st.spinner("Searching OpenStreetMap..."):
                try:
                    loc = facilities.geocode(place.strip())
                    if loc is None:
                        st.error("Could not find that place. Try adding the city name.")
                    else:
                        st.session_state["loc"] = loc
                        st.session_state["facility_results"] = facilities.nearby(loc[0], loc[1], radius, kinds)
                except Exception:
                    st.error("Live search is unavailable right now.")
                    st.markdown(f"[Search on Google Maps](https://www.google.com/maps/search/hospitals+near+{place.strip().replace(' ', '+')})")
    res = st.session_state.get("facility_results")
    if res is not None:
        st.caption(f"Results near: {st.session_state['loc'][2]}")
        if not res:
            st.info("Nothing found - try a bigger radius.")
        else:
            df = pd.DataFrame(res)
            st.map(df.rename(columns={"lon": "longitude", "lat": "latitude"})[["latitude", "longitude"]])
            st.dataframe(df[["name", "type", "km", "phone", "hours", "map"]], hide_index=True,
                         column_config={"km": "Distance (km)", "map": st.column_config.LinkColumn("Map", display_text="Open")})
    st.caption("Data © OpenStreetMap contributors. Listings may be incomplete - phone and hours come from volunteers.")

# ---- 3. Appointments
with tab_apt:
    st.subheader("📅 Book a doctor appointment")
    st.caption("Doctors shown are sample data for the demo.")
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))
    if apt_locked:
        st.warning(f"🔒 Your {plan['label']} plan allows {plan['appointments']} appointment(s). "
                   "Upgrade in the **⭐ Plans** tab to book more.")
    specs = sorted(doctors.specialty.unique())
    want = DISEASE_INFO.get(last["top"][0][0], ("", "General Physician"))[1] if last else "General Physician"
    spec = st.selectbox("Specialty", specs, index=specs.index(want) if want in specs else 0)
    today = db.now().date()
    day = st.date_input("Date", value=today, min_value=today, max_value=today + dt.timedelta(days=14))
    cand = doctors[doctors.specialty == spec].copy()
    loc = st.session_state.get("loc")
    if loc:
        cand["km"] = cand.apply(lambda r: round(facilities.haversine(loc[0], loc[1], r.lat, r.lon), 1), axis=1)
        cand = cand.sort_values("km")
        st.caption(f"Sorted by distance from {loc[2].split(',')[0]}.")
    else:
        cand = cand.sort_values("name")
        st.caption("Tip: search your location in 📍 Nearby Facilities to sort doctors by distance.")
    cand["slots"] = cand.apply(lambda r: free_slots(r, day), axis=1)
    view = pd.DataFrame({
        "Doctor": cand["name"], "Clinic": cand["clinic"], "Area": cand["area"],
        "Fee (Rs)": cand["fee"], "Free slots": cand["slots"].apply(len)})
    if loc:
        view["Km"] = cand["km"]
    st.dataframe(view, hide_index=True)
    options = {int(r.id): f"{r['name']} - {r.clinic}, {r.area} ({len(r.slots)} free)" for _, r in cand.iterrows()}
    did = st.selectbox("Choose doctor", list(options), format_func=options.get)
    doc = cand[cand.id == did].iloc[0]
    if not doc["slots"]:
        st.info("No free slots on this date. Try another day.")
    else:
        slot = st.selectbox("Time slot", doc["slots"], format_func=to12)
        if st.button("Confirm booking", type="primary", disabled=apt_locked):
            sym = ", ".join(pretty(s) for s in last["symptoms"]) if last else ""
            dis = last["top"][0][0] if last else ""
            if db.book(user["id"], did, day.isoformat(), slot, sym, dis):
                st.session_state["flash"] = (f"Booked with {doc['name']} on {day:%d %b %Y} at {to12(slot)}. "
                                             f"Fee Rs {doc['fee']}, pay at the clinic.")
                st.rerun()
            else:
                st.error("Sorry, that slot was just taken. Please pick another.")
    st.divider()
    st.subheader("My appointments")
    mine = db.user_appointments(user["id"])
    if not mine:
        st.caption("No appointments yet.")
    names = {int(r.id): f"{r['name']} ({r.clinic}, {r.area})" for _, r in doctors.iterrows()}
    for a in mine:
        c1, c2 = st.columns([5, 1])
        c1.write(f"**#{a['id']}** {names.get(a['doctor_id'], '?')} - {a['date']} {to12(a['slot'])} - **{a['status']}**")
        if a["status"] == "Booked" and c2.button("Cancel", key=f"cancel_{a['id']}"):
            db.cancel_appointment(a["id"], user["id"])
            st.rerun()

# ---- 4. Medicine delivery
with tab_med:
    st.subheader("💊 Medicine delivery")
    st.caption("Medicines are delivered only against a prescription written by your doctor after consultation. "
               "This app never recommends medicines by itself.")
    done = [a for a in db.user_appointments(user["id"]) if a["status"] == "Completed"]
    if not done:
        st.info("No completed consultations yet. After your doctor finishes the consultation and "
                "writes a prescription, you can order the medicines here.")
    names = {int(r.id): r["name"] for _, r in doctors.iterrows()}
    for a in done:
        rx = db.prescription(a["id"])
        with st.expander(f"Consultation #{a['id']} - {names.get(a['doctor_id'])} - {a['date']}", expanded=True):
            st.write(f"**Doctor's advice:** {a['notes'] or '-'}")
            if not rx:
                st.caption("No medicines prescribed.")
                continue
            st.dataframe(pd.DataFrame(rx).rename(columns={"medicine": "Medicine", "dosage": "Dosage", "qty": "Qty"}),
                         hide_index=True)
            order = db.get_order(a["id"])
            if order:
                step = db.ORDER_STEPS.index(order["status"])
                st.write(f"**Order #{order['id']}: {order['status']}**  (delivery fee Rs {order['fee']:.0f})")
                st.progress((step + 1) / len(db.ORDER_STEPS))
                st.caption(f"Deliver to: {order['address']}")
                if order["status"] != "Delivered" and st.button("Advance status (demo)", key=f"adv_{order['id']}"):
                    db.advance_order(order["id"])
                    st.rerun()
            else:
                fee = plan["delivery_fee"]
                with st.form(f"order_{a['id']}"):
                    addr = st.text_area("Delivery address")
                    st.write(f"Delivery fee: **{'FREE' if fee == 0 else f'Rs {fee}'}** ({plan['label']} plan)")
                    go = st.form_submit_button("Place order", type="primary")
                if go:
                    if len(addr.strip()) < 10:
                        st.error("Please enter your full delivery address.")
                    else:
                        db.place_order(user["id"], a["id"], addr.strip(), user["phone"], fee)
                        st.rerun()

# ---- 5. Plans
with tab_plan:
    st.subheader("⭐ Subscription plans")
    st.caption("Demo only - payment is simulated. A real deployment would use a payment gateway such as Razorpay.")
    cols = st.columns(len(PLANS))
    for col, (key, p) in zip(cols, PLANS.items()):
        with col:
            with st.container(border=True):
                st.markdown(f"### {p['label']}")
                price = "Free" if p["price"] == 0 else "Rs " + str(p["price"]) + "/month"
                st.markdown("**" + price + "**")
                for f in p["features"]:
                    st.write("✔️ " + f)
                if user["plan"] == key:
                    st.success("Current plan")
                elif key != "free":
                    if st.button(f"Subscribe to {p['label']} (demo payment)", key=f"sub_{key}"):
                        db.set_plan(user["id"], key)
                        st.rerun()
