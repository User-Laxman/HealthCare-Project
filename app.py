# ============================================
#   PraanAI — Flask Backend API
#   Team PraanAI | AI for Healthcare
#   v2.0 — Role-Based Access Control (RBAC)
# ============================================

from flask import Flask, request, jsonify, render_template, session, redirect, url_for, flash
from flask_socketio import SocketIO, emit
from werkzeug.security import generate_password_hash, check_password_hash
import pickle
import numpy as np
import sqlite3
import os
import functools

app = Flask(__name__)
app.config['SECRET_KEY'] = 'praanai_secret_2025_key'
socketio = SocketIO(app, cors_allowed_origins="*")

# ── Load ML Model ─────────────────────────────
print("[*] Loading PraanAI Model...")
model = pickle.load(open('model/triage_model.pkl', 'rb'))
le    = pickle.load(open('model/label_encoder.pkl', 'rb'))
print("[OK] Model Loaded!")

# ── ESI Label Mapping ─────────────────────────
ESI_LABELS = {
    0: {'level': 2, 'label': 'EMERGENT',    'color': 'orange'},
    1: {'level': 3, 'label': 'URGENT',      'color': 'yellow'},
    2: {'level': 4, 'label': 'LESS URGENT', 'color': 'green'},
    3: {'level': 5, 'label': 'NON URGENT',  'color': 'gray'},
}

# ── Fallback Values (if device not available) ─
FALLBACKS = {
    'sbp':        120,
    'dbp':        80,
    'hr':         80,
    'rr':         18,
    'bt':         36.6,
    'saturation': 97,
}

# ── High Risk Fields ───────────────────────────
HIGH_RISK_FIELDS = ['sbp', 'dbp', 'saturation']


# ══════════════════════════════════════════
#   DATABASE SETUP
# ══════════════════════════════════════════

def get_db():
    conn = sqlite3.connect('praanai.db')
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()

    # Users table
    conn.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            username     TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role         TEXT NOT NULL CHECK(role IN ('nurse','doctor','admin')),
            full_name    TEXT,
            is_active    INTEGER DEFAULT 1,
            created_at   DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Patients table (with submitted_by)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            name           TEXT,
            age            INTEGER,
            chief_complain TEXT,
            pain           INTEGER,
            sbp            REAL,
            dbp            REAL,
            hr             REAL,
            saturation     REAL,
            esi_level      INTEGER,
            esi_label      TEXT,
            na_fields      TEXT,
            warning_level  TEXT,
            submitted_by   TEXT,
            timestamp      DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Migrate existing patients table if submitted_by or bed_id columns are missing
    try:
        conn.execute('ALTER TABLE patients ADD COLUMN submitted_by TEXT')
    except Exception:
        pass

    try:
        conn.execute('ALTER TABLE patients ADD COLUMN bed_id INTEGER')
    except Exception:
        pass

    # Wards table
    conn.execute('''
        CREATE TABLE IF NOT EXISTS wards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            total_beds INTEGER NOT NULL
        )
    ''')

    # Beds table
    conn.execute('''
        CREATE TABLE IF NOT EXISTS beds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ward_id INTEGER,
            bed_number INTEGER NOT NULL,
            status TEXT DEFAULT 'available' CHECK(status IN ('available', 'occupied', 'maintenance')),
            patient_id INTEGER,
            FOREIGN KEY(ward_id) REFERENCES wards(id),
            FOREIGN KEY(patient_id) REFERENCES patients(id)
        )
    ''')

    conn.commit()

    # ── Seed Default Accounts ──────────────────
    _seed_user(conn, 'admin',  'admin123', 'admin',  'System Administrator')
    _seed_user(conn, 'doctor', 'doctor123', 'doctor', 'Dr. Chief Physician')

    # ── Seed Default Wards & Beds ──────────────
    _seed_wards_and_beds(conn)

    conn.commit()
    conn.close()
    print("[OK] Database Ready!")

def _seed_wards_and_beds(conn):
    wards = [
        ('Emergency Dept', 10),
        ('ICU', 5),
        ('General Ward', 20)
    ]
    for w_name, t_beds in wards:
        existing = conn.execute('SELECT id FROM wards WHERE name = ?', (w_name,)).fetchone()
        if not existing:
            cursor = conn.execute('INSERT INTO wards (name, total_beds) VALUES (?,?)', (w_name, t_beds))
            ward_id = cursor.lastrowid
            # Generate beds
            for b in range(1, t_beds + 1):
                conn.execute(
                    'INSERT INTO beds (ward_id, bed_number, status) VALUES (?,?,?)',
                    (ward_id, b, 'available')
                )
            print(f"  [OK] Seeded Ward: '{w_name}' with {t_beds} beds")

def _seed_user(conn, username, password, role, full_name):
    existing = conn.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone()
    if not existing:
        conn.execute(
            'INSERT INTO users (username, password_hash, role, full_name) VALUES (?,?,?,?)',
            (username, generate_password_hash(password), role, full_name)
        )
        print(f"  [OK] Seeded {role}: '{username}'")
init_db()


# ══════════════════════════════════════════
#   AUTH DECORATORS
# ══════════════════════════════════════════

def login_required(f):
    """Redirect to /login if user is not authenticated."""
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def role_required(*roles):
    """Return 403 or redirect if user's role is not in the allowed set."""
    def decorator(f):
        @functools.wraps(f)
        def decorated(*args, **kwargs):
            if 'user_id' not in session:
                return redirect(url_for('login'))
            if session.get('role') not in roles:
                # Redirect each role to their home
                role = session.get('role')
                if role == 'nurse':
                    return redirect(url_for('index'))
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated
    return decorator


# ══════════════════════════════════════════
#   AUTH ROUTES
# ══════════════════════════════════════════

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return _redirect_by_role(session['role'])

    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        role_hint = request.form.get('role_hint', '')   # 'nurse' or 'doctor'

        conn = get_db()
        user = conn.execute(
            'SELECT * FROM users WHERE username = ? AND is_active = 1', (username,)
        ).fetchone()
        conn.close()

        if user and check_password_hash(user['password_hash'], password):
            # Validate role matches toggle selection (nurse vs doctor/admin)
            if role_hint == 'nurse' and user['role'] != 'nurse':
                error = 'This account is not a Nurse account.'
            elif role_hint == 'doctor' and user['role'] not in ('doctor', 'admin'):
                error = 'This account is not a Doctor / Admin account.'
            else:
                session.clear()
                session['user_id']  = user['id']
                session['username'] = user['username']
                session['role']     = user['role']
                session['name']     = user['full_name'] or user['username']
                return _redirect_by_role(user['role'])
        else:
            error = 'Invalid username or password.'

    return render_template('login.html', error=error)

def _redirect_by_role(role):
    if role == 'nurse':
        return redirect(url_for('index'))
    elif role in ('doctor', 'admin'):
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


# ══════════════════════════════════════════
#   ADMIN ROUTES
# ══════════════════════════════════════════

@app.route('/admin')
@role_required('admin')
def admin_panel():
    conn = get_db()
    nurses = conn.execute(
        "SELECT id, username, full_name, is_active, created_at FROM users WHERE role='nurse' ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return render_template('admin.html', nurses=nurses)

@app.route('/admin/create-nurse', methods=['POST'])
@role_required('admin')
def create_nurse():
    data      = request.json or {}
    username  = data.get('username', '').strip()
    password  = data.get('password', '').strip()
    full_name = data.get('full_name', '').strip()

    if not username or not password or not full_name:
        return jsonify({'success': False, 'error': 'All fields required.'})

    try:
        conn = get_db()
        conn.execute(
            'INSERT INTO users (username, password_hash, role, full_name) VALUES (?,?,?,?)',
            (username, generate_password_hash(password), 'nurse', full_name)
        )
        conn.commit()
        conn.close()
        return jsonify({'success': True, 'message': f"Nurse '{full_name}' created successfully."})
    except sqlite3.IntegrityError:
        return jsonify({'success': False, 'error': f"Username '{username}' already exists."})

@app.route('/admin/toggle-nurse/<int:nurse_id>', methods=['POST'])
@role_required('admin')
def toggle_nurse(nurse_id):
    conn = get_db()
    nurse = conn.execute('SELECT is_active FROM users WHERE id = ? AND role = ?', (nurse_id, 'nurse')).fetchone()
    if not nurse:
        conn.close()
        return jsonify({'success': False, 'error': 'Nurse not found.'})
    new_status = 0 if nurse['is_active'] else 1
    conn.execute('UPDATE users SET is_active = ? WHERE id = ?', (new_status, nurse_id))
    conn.commit()
    conn.close()
    return jsonify({'success': True, 'is_active': new_status})

@app.route('/admin/nurses', methods=['GET'])
@role_required('admin')
def list_nurses():
    conn = get_db()
    nurses = conn.execute(
        "SELECT id, username, full_name, is_active, created_at FROM users WHERE role='nurse' ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return jsonify([dict(n) for n in nurses])


# ══════════════════════════════════════════
#   PAGE ROUTES (role-guarded)
# ══════════════════════════════════════════

@app.route('/')
@role_required('nurse')
def index():
    return render_template('index.html')

@app.route('/dashboard')
@role_required('doctor', 'admin')
def dashboard():
    return render_template('dashboard.html')

@app.route('/search')
@role_required('doctor', 'admin')
def search():
    return render_template('search.html')

@app.route('/reports')
@role_required('doctor', 'admin')
def reports():
    return render_template('reports.html')


# ══════════════════════════════════════════
#   PREDICT ROUTE
# ══════════════════════════════════════════

@app.route('/predict', methods=['POST'])
@role_required('nurse')
def predict():
    try:
        data = request.json
        na_fields     = data.get('na_fields', [])
        used_fallback = []

        def get_val(key):
            val = data.get(key)
            if val is None or str(val).strip() == '':
                used_fallback.append(key)
                return FALLBACKS[key]
            try:
                return float(val)
            except Exception:
                used_fallback.append(key)
                return FALLBACKS[key]

        complaint = data.get('chief_complain', 'pain')
        complaint_encoded = le.transform([complaint])[0] if complaint in le.classes_ else 0

        # Base vitals
        age        = float(data.get('age', 30))
        arrival    = float(data.get('arrival_mode', 1))
        pain       = float(data.get('pain', 1))
        nrs_pain   = float(data.get('nrs_pain', 5))
        sbp        = get_val('sbp')
        dbp        = get_val('dbp')
        hr         = get_val('hr')
        rr         = get_val('rr')
        bt         = get_val('bt')
        saturation = get_val('saturation')

        # Engineered features
        pulse_pressure = sbp - dbp
        shock_index    = hr / (sbp if sbp > 0 else 1)
        fever          = 1 if bt > 38 else 0
        low_spo2       = 1 if saturation < 94 else 0
        high_pain      = 1 if nrs_pain > 7 else 0
        hypertension   = 1 if sbp > 140 else 0
        hypotension    = 1 if sbp < 90 else 0
        tachycardia    = 1 if hr > 100 else 0

        features = np.array([[
            age, arrival, float(complaint_encoded), pain, nrs_pain,
            sbp, dbp, hr, rr, bt, saturation,
            pulse_pressure, shock_index, fever, low_spo2,
            high_pain, hypertension, hypotension, tachycardia
        ]])

        prediction    = model.predict(features)[0]
        esi_info      = ESI_LABELS[int(prediction)]
        all_fallbacks = list(set(na_fields + used_fallback))
        fallback_note = ', '.join(all_fallbacks).upper() if all_fallbacks else 'None'

        # ── Smart Warning System ──────────────────
        high_risk_used = [f for f in all_fallbacks if f in HIGH_RISK_FIELDS]
        low_risk_used  = [f for f in all_fallbacks if f not in HIGH_RISK_FIELDS]

        if high_risk_used:
            warning = (
                f"VERIFY MANUALLY: "
                f"{', '.join(high_risk_used).upper()} was not measured. "
                f"Fallback (average) value was used. "
                f"AI decision may NOT be accurate -- doctor must confirm before treatment."
            )
            warning_level = 'high'
        elif low_risk_used:
            warning = (
                f"Note: {', '.join(low_risk_used).upper()} used fallback average value. "
                f"These are low-risk fields -- AI decision is still reliable."
            )
            warning_level = 'low'
        else:
            warning       = None
            warning_level = None

        submitted_by = session.get('name', session.get('username', 'Unknown'))
        print(f"Patient: {data.get('name')} | ESI: {esi_info['level']} | Nurse: {submitted_by} | Warning: {warning_level or 'None'}")

        conn = get_db()
        conn.execute('''
            INSERT INTO patients
            (name, age, chief_complain, pain, sbp, dbp, hr,
             saturation, esi_level, esi_label, na_fields, warning_level, submitted_by)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (
                data.get('name'), data.get('age'), data.get('chief_complain'),
                data.get('pain'), get_val('sbp'), get_val('dbp'), get_val('hr'),
                get_val('saturation'), esi_info['level'], esi_info['label'],
                fallback_note, warning_level or 'none', submitted_by,
            ))
        conn.commit()
        conn.close()

        result = {
            'name':          data.get('name'),
            'age':           data.get('age'),
            'complaint':     data.get('chief_complain'),
            'esi_level':     esi_info['level'],
            'esi_label':     esi_info['label'],
            'color':         esi_info['color'],
            'fallbacks':     all_fallbacks,
            'warning':       warning,
            'warning_level': warning_level,
            'submitted_by':  submitted_by,
        }

        socketio.emit('new_patient', result)
        return jsonify({'success': True, 'result': result})

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'success': False, 'error': str(e)})


# ══════════════════════════════════════════
#   DATA API
# ══════════════════════════════════════════

@app.route('/patients', methods=['GET'])
@role_required('doctor', 'admin')
def get_patients():
    conn = get_db()
    cursor = conn.execute('''
        SELECT id, name, age, chief_complain, esi_level, esi_label,
               timestamp, na_fields, warning_level, submitted_by, bed_id
        FROM patients ORDER BY esi_level ASC, timestamp ASC
    ''')
    patients = []
    for row in cursor.fetchall():
        patients.append({
            'id':            row[0],
            'name':          row[1],
            'age':           row[2],
            'complaint':     row[3],
            'esi_level':     row[4],
            'esi_label':     row[5],
            'timestamp':     row[6],
            'na_fields':     row[7],
            'warning_level': row[8],
            'submitted_by':  row[9] or '—',
            'bed_id':        row[10]
        })
    conn.close()
    return jsonify(patients)


# ══════════════════════════════════════════
#   BED MANAGEMENT API
# ══════════════════════════════════════════

@app.route('/beds', methods=['GET'])
@role_required('doctor', 'admin')
def bed_board():
    return render_template('beds.html')

@app.route('/api/beds', methods=['GET'])
@role_required('doctor', 'admin')
def api_get_beds():
    conn = get_db()
    
    # Get all wards
    wards_cursor = conn.execute('SELECT id, name, total_beds FROM wards')
    wards = [{'id': row[0], 'name': row[1], 'total_beds': row[2], 'beds': []} for row in wards_cursor.fetchall()]
    
    # Get all beds
    beds_cursor = conn.execute('''
        SELECT b.id, b.ward_id, b.bed_number, b.status, b.patient_id, 
               p.name, p.age, p.esi_level, p.esi_label
        FROM beds b
        LEFT JOIN patients p ON b.patient_id = p.id
    ''')
    
    beds_data = {}
    for row in beds_cursor.fetchall():
        ward_id = row[1]
        if ward_id not in beds_data:
            beds_data[ward_id] = []
            
        bed_dict = {
            'id': row[0],
            'bed_number': row[2],
            'status': row[3],
            'patient_id': row[4],
            'patient_name': row[5],
            'patient_age': row[6],
            'esi_level': row[7],
            'esi_label': row[8]
        }
        beds_data[ward_id].append(bed_dict)
        
    for w in wards:
        w['beds'] = beds_data.get(w['id'], [])
        
    conn.close()
    return jsonify({'success': True, 'wards': wards})

@app.route('/api/assign_bed', methods=['POST'])
@role_required('doctor', 'admin')
def assign_bed():
    data = request.json
    patient_id = data.get('patient_id')
    bed_id = data.get('bed_id')
    
    if not patient_id or not bed_id:
        return jsonify({'success': False, 'error': 'Missing patient_id or bed_id'})
        
    conn = get_db()
    
    # Check if bed is available
    bed = conn.execute('SELECT status FROM beds WHERE id = ?', (bed_id,)).fetchone()
    if not bed or bed[0] != 'available':
        conn.close()
        return jsonify({'success': False, 'error': 'Bed is not available'})
        
    # Check if patient already has a bed
    patient = conn.execute('SELECT bed_id FROM patients WHERE id = ?', (patient_id,)).fetchone()
    if patient and patient[0]:
        # Free old bed
        conn.execute("UPDATE beds SET status = 'available', patient_id = NULL WHERE id = ?", (patient[0],))
        
    # Assign new bed
    conn.execute("UPDATE beds SET status = 'occupied', patient_id = ? WHERE id = ?", (patient_id, bed_id))
    conn.execute("UPDATE patients SET bed_id = ? WHERE id = ?", (bed_id, patient_id))
    conn.commit()
    conn.close()
    
    # Broadcast change
    socketio.emit('bed_updated', {'action': 'assigned', 'bed_id': bed_id, 'patient_id': patient_id})
    return jsonify({'success': True})

@app.route('/api/release_bed', methods=['POST'])
@role_required('doctor', 'admin')
def release_bed():
    data = request.json
    bed_id = data.get('bed_id')
    
    if not bed_id:
        return jsonify({'success': False, 'error': 'Missing bed_id'})
        
    conn = get_db()
    
    # Get patient ID
    bed = conn.execute('SELECT patient_id FROM beds WHERE id = ?', (bed_id,)).fetchone()
    if bed and bed[0]:
        conn.execute('UPDATE patients SET bed_id = NULL WHERE id = ?', (bed[0],))
        
    conn.execute("UPDATE beds SET status = 'available', patient_id = NULL WHERE id = ?", (bed_id,))
    conn.commit()
    conn.close()
    
    socketio.emit('bed_updated', {'action': 'released', 'bed_id': bed_id})
    return jsonify({'success': True})


# ══════════════════════════════════════════
#   CONTEXT PROCESSOR — inject session user
# ══════════════════════════════════════════

@app.context_processor
def inject_user():
    return {
        'current_user': {
            'id':       session.get('user_id'),
            'username': session.get('username'),
            'role':     session.get('role'),
            'name':     session.get('name'),
        }
    }


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  PraanAI Server -- v2.0 RBAC Edition")
    print("="*50)
    print("  Login Page    -> http://localhost:5000/login")
    print("  Patient Form  -> http://localhost:5000  (Nurse)")
    print("  Dashboard     -> http://localhost:5000/dashboard  (Doctor/Admin)")
    print("  Admin Panel   -> http://localhost:5000/admin  (Admin)")
    print()
    print("  Default credentials:")
    print("  Admin  : admin / admin123")
    print("  Doctor : doctor / doctor123")
    print("="*50 + "\n")
    socketio.run(app, debug=True, port=5000, allow_unsafe_werkzeug=True)