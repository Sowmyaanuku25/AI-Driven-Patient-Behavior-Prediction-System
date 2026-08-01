from flask import Flask,render_template,request,redirect,session,send_file
import sqlite3,pickle,csv,io
from datetime import datetime

app=Flask(__name__)
app.secret_key="secret"

# Load model and scaler
model=pickle.load(open("patient_model.pkl","rb"))
scaler=pickle.load(open("scaler.pkl","rb"))

def init_db():
    conn=sqlite3.connect("patients.db")
    conn.execute("CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY,username TEXT,password TEXT)")
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY,
        age REAL,
        history REAL,
        missed REAL,
        adherence REAL,
        result TEXT,
        username TEXT,
        created_at TEXT,
        patient_name TEXT,
        patient_number TEXT,
        patient_address TEXT,
        patient_disease TEXT
    )""")
    
# Migrate existing table - add missing columns
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(predictions)")
    columns = [column[1] for column in cursor.fetchall()]
    
    new_columns = ['patient_name', 'patient_number', 'patient_address', 'patient_disease', 'confidence']
    for col in new_columns:
        if col not in columns:
            cursor.execute(f"ALTER TABLE predictions ADD COLUMN {col} {'REAL' if col=='confidence' else 'TEXT'}")
    
    conn.commit()
    conn.close()

init_db()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/register",methods=["GET","POST"])
def register():
    if request.method=="POST":
        u=request.form["username"]
        p=request.form["password"]
        
        # Check if username already exists
        conn=sqlite3.connect("patients.db")
        existing=conn.execute("SELECT * FROM users WHERE username=?",(u,)).fetchone()
        if existing:
            conn.close()
            return render_template("register.html",error="Username already exists!")
        
        conn.execute("INSERT INTO users(username,password) VALUES(?,?)",(u,p))
        conn.commit()
        conn.close()
        return redirect("/login")
    return render_template("register.html")

@app.route("/login",methods=["GET","POST"])
def login():
    if request.method=="POST":
        u=request.form["username"]
        p=request.form["password"]
        conn=sqlite3.connect("patients.db")
        user=conn.execute("SELECT * FROM users WHERE username=? AND password=?",(u,p)).fetchone()
        conn.close()
        if user:
            session["user"]=u
            session["is_admin"] = (u == "admin")  # Simple admin check
            return redirect("/predict")
        else:
            return render_template("login.html",error="Invalid username or password!")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("user",None)
    session.pop("is_admin",None)
    return redirect("/")

@app.route("/predict")
def predict():
    if not session.get("user"):
        return redirect("/login")
    return render_template("predict.html")

@app.route("/result",methods=["POST"])
def result():
    if not session.get("user"):
        return redirect("/login")
    
    age=float(request.form["age"])
    history=float(request.form["history"])
    missed=float(request.form["missed"])
    adherence=float(request.form["adherence"])
    patient_name=request.form.get("patient_name", "")
    patient_number=request.form.get("patient_number", "")
    patient_address=request.form.get("patient_address", "")
    patient_disease=request.form.get("patient_disease", "")

    # Input validation and behavior checks
    def validate_inputs(age, history, missed, adherence):
        errors = []
        if not (1 <= age <= 120):
            errors.append(f"Age must be 1-120 (got {age})")
        if not (0 <= history <= 10):
            errors.append(f"History must be 0-10 (got {history})")
        if not (0 <= missed <= 50):
            errors.append(f"Missed appts must be 0-50 (got {missed})")
        if adherence not in [0, 1]:
            errors.append(f"Adherence must be 0 or 1 (got {adherence})")
        return errors

    errors = validate_inputs(age, history, missed, adherence)
    if errors:
        return render_template("predict.html", errors=errors, age=age, history=history, missed=missed, adherence=adherence,
                               patient_name=patient_name, patient_number=patient_number,
                               patient_address=patient_address, patient_disease=patient_disease)

    # Behavior flags
    high_missed = missed > 5
    low_adherence = adherence == 0
    outlier_age = age < 18 or age > 80
    risk_flags = {
        'high_missed': high_missed,
        'low_adherence': low_adherence,
        'outlier_age': outlier_age,
        'risk_score': (missed * 0.4 + (1-adherence)*3 + (1 if outlier_age else 0))
    }

    # Fix: Pad 5th feature (income) with scaler mean, since trained on 5 feats
    income_mean = scaler.mean_[4]
    print(f"Debug: Scaler n_features_in_={scaler.n_features_in_}, padding income_mean={income_mean:.2f}")
    data = scaler.transform([[age, history, missed, adherence, income_mean]])
    pred = model.predict(data)[0]
    
    # Confidence (assume sklearn model with predict_proba)
    try:
        proba = model.predict_proba(data)[0]
        confidence = max(proba)
        pred_class = 'good' if pred==1 else 'poor'
        confidence = proba[int(pred)]  # confidence in predicted class
    except AttributeError:
        confidence = 0.85  # fallback

    result_text = "Good Behavior" if pred==1 else "Poor Behavior"
    
    # Poor prediction explanation
    if pred == 0:
        explanation = []
        if high_missed: explanation.append("High missed appointments")
        if low_adherence: explanation.append("Low medication adherence")
        if outlier_age: explanation.append("Unusual age")
        explanation_str = "; ".join(explanation) or "Model detected poor patterns"
    else:
        explanation_str = "Good patterns detected"
    
    # Get username
    username=session.get("user")
    created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Save with confidence
    conn = sqlite3.connect("patients.db")
    conn.execute("""INSERT INTO predictions(age,history,missed,adherence,result,username,created_at,patient_name,patient_number,patient_address,patient_disease,confidence) 
                 VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                 (age,history,missed,adherence,result_text,username,created_at,patient_name,patient_number,patient_address,patient_disease,confidence))
    conn.commit()
    conn.close()

    return render_template("result.html", result=result_text, age=int(age),
                         history=int(history), missed=int(missed), adherence=adherence,
                         patient_name=patient_name, patient_number=patient_number,
                         patient_address=patient_address, patient_disease=patient_disease,
                         confidence=confidence, risk_flags=risk_flags, explanation=explanation_str)

@app.route("/admin")
def admin():
    if not session.get("user"):
        return redirect("/login")
    
    conn=sqlite3.connect("patients.db")
    data=conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    
    # Get statistics
    good=conn.execute("SELECT count(*) FROM predictions WHERE result='Good Behavior'").fetchone()[0]
    poor=conn.execute("SELECT count(*) FROM predictions WHERE result='Poor Behavior'").fetchone()[0]
    
    conn.close()
    return render_template("admin.html",data=data,good=good,poor=poor)

@app.route("/charts")
def charts():
    conn=sqlite3.connect("patients.db")
    good=conn.execute("SELECT count(*) FROM predictions WHERE result='Good Behavior'").fetchone()[0]
    poor=conn.execute("SELECT count(*) FROM predictions WHERE result='Poor Behavior'").fetchone()[0]
    conn.close()
    return render_template("charts.html",good=good,poor=poor)

@app.route("/user_details")
def user_details():
    if not session.get("user"):
        return redirect("/login")
    
    username=session.get("user")
    
    conn=sqlite3.connect("patients.db")
    
    # Get user's predictions
    predictions=conn.execute("""SELECT * FROM predictions WHERE username=? ORDER BY id DESC""",
                           (username,)).fetchall()
    
    # Get user statistics
    good_count=conn.execute("""SELECT count(*) FROM predictions WHERE username=? AND result='Good Behavior'""",
                          (username,)).fetchone()[0]
    poor_count=conn.execute("""SELECT count(*) FROM predictions WHERE username=? AND result='Poor Behavior'""",
                          (username,)).fetchone()[0]
    
    conn.close()
    
    return render_template("user_details.html",predictions=predictions,good_count=good_count,poor_count=poor_count)

@app.route("/delete/<int:id>")
def delete_prediction(id):
    if not session.get("user"):
        return redirect("/login")
    
    conn=sqlite3.connect("patients.db")
    conn.execute("DELETE FROM predictions WHERE id=?",(id,))
    conn.commit()
    conn.close()
    
    return redirect("/admin")

@app.route("/export")
def export_predictions():
    if not session.get("user"):
        return redirect("/login")
    
    conn=sqlite3.connect("patients.db")
    data=conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    conn.close()
    
    # Create CSV
    output=io.StringIO()
    writer=csv.writer(output)
    writer.writerow(['ID','Age','History','Missed','Adherence','Result','Username','Date','Patient Name','Patient Number','Patient Address','Patient Disease'])
    
    for row in data:
        writer.writerow(row)
    
    output.seek(0)
    
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'predictions_{datetime.now().strftime("%Y%m%d")}.csv'
    )

@app.route("/export_user")
def export_user_predictions():
    if not session.get("user"):
        return redirect("/login")
    
    username=session.get("user")
    
    conn=sqlite3.connect("patients.db")
    data=conn.execute("SELECT * FROM predictions WHERE username=? ORDER BY id DESC",(username,)).fetchall()
    conn.close()
    
    # Create CSV
    output=io.StringIO()
    writer=csv.writer(output)
    writer.writerow(['ID','Age','History','Missed','Adherence','Result','Date','Patient Name','Patient Number','Patient Address','Patient Disease'])
    
    for row in data:
        writer.writerow(row[:7])  # Exclude username
    
    output.seek(0)
    
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'my_predictions_{datetime.now().strftime("%Y%m%d")}.csv'
    )

if __name__=="__main__":
    app.run(debug=True)

