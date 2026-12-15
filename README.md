# Health Prediction System (AI/ML)

Symptom-based disease prediction with triage, nearby care, doctor appointments,
subscription plans and prescription-based medicine delivery.

Run locally:  `pip install -r requirements.txt`  then  `streamlit run app.py`
Retrain + evaluate:  `python train_model.py`

## Features
1. **Predict** - Random Forest on 132 symptoms / 41 diseases; top-3 results, confidence, severity (hospital / clinic / physician) and suggested specialist.
2. **Nearby facilities** - hospitals, clinics, doctors, pharmacies around any location (OpenStreetMap: Nominatim + Overpass, no API key).
3. **Appointments** - pick a specialist suggested from the prediction, see doctors sorted by distance and free time slots, book / cancel.
4. **Medicine delivery** - available only after the doctor completes the consultation and writes a prescription (Doctor Portal); patient places the order and tracks status.
5. **Subscription** - Free: 3 predictions + 1 appointment. Plus (Rs 99): unlimited predictions + 3 appointments. Premium (Rs 249): unlimited + free delivery. Payment is simulated.

## Demo notes
- Doctors in `data/doctors.csv` are sample data. Doctor Portal code: set `DOCTOR_PIN` in Streamlit secrets (default `doctor123` for local demo).
- Data is stored in SQLite (`health_app.db`); Streamlit Cloud resets it on restart, so use it as a demo database.
- Sign-in is name + mobile only (no OTP) - demo only.
- Educational prototype, not a medical device.
