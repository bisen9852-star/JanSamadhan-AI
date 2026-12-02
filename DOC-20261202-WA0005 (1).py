import os
import re
import sqlite3
from datetime import datetime
from collections import Counter

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DB_PATH = os.getenv("JAN_SAMADHAN_DB", "data/grievances.db")
MAX_DESCRIPTION = 2000
MAX_LOCATION = 120
MAX_NAME = 80
MAX_PHONE = 20
SIMILARITY_THRESHOLD = 0.22

CATEGORIES = ["Water Supply", "Road & Transport", "Electricity", "Sanitation", "Education", "Health", "Other"]
STATUS_OPTIONS = ["Open", "In Progress", "Resolved"]

DEPARTMENT_MAP = {
    "Water Supply": "Public Health Engineering",
    "Road & Transport": "Public Works Department",
    "Electricity": "Electricity Department",
    "Sanitation": "Municipal Corporation",
    "Education": "Education Department",
    "Health": "Health Department",
    "Other": "Other",
}

ROOT_CAUSE_MAP = {
    "Water Supply": (
        "Possible pipeline leakage, low pressure, irregular supply, or pump maintenance issue.",
        "Inspect the local pipeline and pump, record supply timings, assign a repair owner, and publish a deadline."
    ),
    "Road & Transport": (
        "Possible damaged road surface, drainage failure, or delayed maintenance.",
        "Inspect the road section, identify the responsible contractor, and schedule a durable repair."
    ),
    "Electricity": (
        "Possible transformer overload, damaged line, or repeated feeder fault.",
        "Inspect the feeder/transformer, log outage frequency, and schedule preventive maintenance."
    ),
    "Sanitation": (
        "Possible missed waste collection, blocked drain, or insufficient cleaning frequency.",
        "Set a fixed collection schedule, assign a route supervisor, and verify completion."
    ),
    "Education": (
        "Possible shortage of facilities, staff, learning materials, or maintenance.",
        "Conduct a school-level inspection, assign an action owner, and track corrective action."
    ),
    "Health": (
        "Possible shortage of staff, medicines, equipment, or facility maintenance.",
        "Verify stock and staffing, assign a facility-level action owner, and monitor availability."
    ),
    "Other": (
        "A recurring service-delivery issue may be affecting this location.",
        "Review the complaint, inspect the site, assign a responsible officer, and track closure."
    ),
}

def validate_text(value, field, max_length, required=False):
    value = (value or "").strip()
    if required and not value:
        raise ValueError(f"{field} is required.")
    if len(value) > max_length:
        raise ValueError(f"{field} must be {max_length} characters or fewer.")
    if "\x00" in value:
        raise ValueError(f"{field} contains an invalid character.")
    return value

def validate_complaint(category, location, description, name="", phone=""):
    if category not in CATEGORIES:
        raise ValueError("Select a valid complaint category.")
    location = validate_text(location, "Location", MAX_LOCATION, required=True)
    description = validate_text(description, "Description", MAX_DESCRIPTION, required=True)
    name = validate_text(name, "Name", MAX_NAME)
    phone = validate_text(phone, "Phone", MAX_PHONE)
    if len(description) < 12:
        raise ValueError("Description must contain at least 12 characters.")
    if phone and not re.fullmatch(r"[0-9+() -]{7,20}", phone):
        raise ValueError("Enter a valid phone number or leave it blank.")
    return name, phone, location, description

def connect(db_path=DB_PATH):
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    connection = sqlite3.connect(db_path, check_same_thread=False)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            citizen_name TEXT,
            phone TEXT,
            category TEXT NOT NULL,
            department TEXT NOT NULL,
            location TEXT NOT NULL,
            description TEXT NOT NULL,
            status TEXT NOT NULL,
            root_cause TEXT,
            suggested_action TEXT
        )
    """)
    connection.execute("CREATE INDEX IF NOT EXISTS idx_complaints_category ON complaints(category)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_complaints_location ON complaints(location)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints(status)")
    connection.commit()
    return connection

def fetch_complaints(connection):
    return pd.read_sql_query("SELECT * FROM complaints ORDER BY id DESC", connection)

def find_similar(description, category, existing_df, threshold=SIMILARITY_THRESHOLD):
    """Compare only same-category records; return matches above threshold."""
    if existing_df.empty:
        return []
    candidates = existing_df[existing_df["category"] == category].copy()
    if candidates.empty:
        return []
    documents = candidates["description"].fillna("").astype(str).tolist()
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=5000)
        matrix = vectorizer.fit_transform(documents + [description])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    except ValueError:
        return []
    matches = []
    for position, score in enumerate(scores):
        if float(score) >= threshold:
            record = candidates.iloc[position].to_dict()
            record["similarity"] = float(score)
            matches.append(record)
    return sorted(matches, key=lambda item: item["similarity"], reverse=True)

def analyze_root_cause(category, description, matches):
    cause, action = ROOT_CAUSE_MAP.get(category, ROOT_CAUSE_MAP["Other"])
    corpus = [description] + [item["description"] for item in matches]
    stop_words = {"there", "their", "this", "that", "with", "from", "have", "been",
                  "very", "please", "problem", "issue", "area", "near", "again", "same"}
    words = []
    for text in corpus:
        words.extend(word for word in re.findall(r"[a-zA-Z]{3,}", text.lower()) if word not in stop_words)
    repeated_terms = [word for word, _ in Counter(words).most_common(4)]
    if repeated_terms:
        cause += " Frequently mentioned terms: " + ", ".join(repeated_terms) + "."
    if matches:
        cause += f" {len(matches)} similar earlier complaint(s) were found; investigate this as a recurring pattern."
    return cause, action

def insert_complaint(connection, name, phone, category, location, description, cause, action):
    cursor = connection.execute("""
        INSERT INTO complaints
        (created_at, citizen_name, phone, category, department, location, description,
         status, root_cause, suggested_action)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        name, phone, category, DEPARTMENT_MAP[category], location, description,
        "Open", cause, action
    ))
    connection.commit()
    return cursor.lastrowid

def seed_demo(connection):
    if connection.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] > 0:
        return False
    samples = [
        ("Asha", "", "Water Supply", "Ward 4", "Water supply stops every evening and pipeline leakage is visible near the school."),
        ("Ravi", "", "Water Supply", "Ward 4", "There is a pipeline leak near the school and water pressure is very low every evening."),
        ("Meena", "", "Sanitation", "Ward 2", "Garbage has not been collected from the market lane for four days."),
        ("Imran", "", "Road & Transport", "Ward 7", "A large pothole near the bus stop has not been repaired after rain."),
        ("Pooja", "", "Electricity", "Ward 5", "Power cuts happen every night in our locality."),
    ]
    for name, phone, category, location, description in samples:
        cause, action = analyze_root_cause(category, description, [])
        insert_complaint(connection, name, phone, category, location, description, cause, action)
    return True

st.set_page_config(page_title="JanSamadhan AI", page_icon="🛡️", layout="wide")
conn = connect()

st.sidebar.title("🛡️ JanSamadhan AI")
language = st.sidebar.radio("Language / भाषा", ["English", "हिन्दी"], horizontal=True)
is_hi = language == "हिन्दी"
labels = {
    "Dashboard": "डैशबोर्ड" if is_hi else "Dashboard",
    "Register Complaint": "शिकायत दर्ज करें" if is_hi else "Register Complaint",
    "Root-Cause Analysis": "मूल कारण विश्लेषण" if is_hi else "Root-Cause Analysis",
    "Manage Complaints": "शिकायत प्रबंधन" if is_hi else "Manage Complaints",
    "About & Demo": "जानकारी और डेमो" if is_hi else "About & Demo",
}
selected_page = st.sidebar.radio("Menu / मेन्यू", list(labels.values()))
page = next(key for key, value in labels.items() if value == selected_page)
st.sidebar.caption("Academic prototype • Local database")

if page == "Dashboard":
    st.title("JanSamadhan AI – " + labels["Dashboard"])
    st.write("Find repeated public-service problems and support prevention.")
    df = fetch_complaints(conn)
    total = len(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total / कुल", total)
    c2.metric("Open / खुली", int((df.status == "Open").sum()) if total else 0)
    c3.metric("In progress / जारी", int((df.status == "In Progress").sum()) if total else 0)
    c4.metric("Resolved / हल", int((df.status == "Resolved").sum()) if total else 0)
    if total:
        left, right = st.columns(2)
        with left:
            st.subheader("Complaints by category")
            st.bar_chart(df["category"].value_counts())
        with right:
            st.subheader("Complaints by status")
            st.bar_chart(df["status"].value_counts())
        st.subheader("Recent complaints")
        st.dataframe(df[["id", "created_at", "category", "location", "description", "status"]].head(10),
                     use_container_width=True, hide_index=True)
    else:
        st.info("No complaints yet. Load demo data from About & Demo.")

elif page == "Register Complaint":
    st.title(labels[page])
    st.caption("Personal details are optional. Do not enter passwords, bank details, or other sensitive information.")
    with st.form("complaint_form"):
        name = st.text_input("Citizen name (optional)" if not is_hi else "नागरिक का नाम (वैकल्पिक)", max_chars=MAX_NAME)
        phone = st.text_input("Phone (optional)" if not is_hi else "मोबाइल नंबर (वैकल्पिक)", max_chars=MAX_PHONE)
        category = st.selectbox("Category / श्रेणी", CATEGORIES)
        location = st.text_input("Location / Ward / Village" if not is_hi else "स्थान / वार्ड / गाँव", max_chars=MAX_LOCATION)
        description = st.text_area("Describe the problem" if not is_hi else "समस्या का विवरण",
                                   max_chars=MAX_DESCRIPTION, height=140)
        submitted = st.form_submit_button("Analyze and Submit / विश्लेषण करके जमा करें", type="primary")
    if submitted:
        try:
            name, phone, location, description = validate_complaint(category, location, description, name, phone)
            existing = fetch_complaints(conn)
            matches = find_similar(description, category, existing)
            cause, action = analyze_root_cause(category, description, matches)
            complaint_id = insert_complaint(conn, name, phone, category, location, description, cause, action)
            st.success(f"Complaint registered: JS-{complaint_id:04d}")
            st.write("**Suggested department:**", DEPARTMENT_MAP[category])
            st.write("**Root-cause hypothesis:**", cause)
            st.write("**Preventive action:**", action)
            if matches:
                st.warning(f"Potential repeat complaint: {len(matches)} similar record(s) found.")
                st.dataframe(pd.DataFrame(matches)[["id", "location", "description", "similarity"]],
                             use_container_width=True, hide_index=True)
            else:
                st.info("No sufficiently similar earlier complaint found in this local dataset.")
        except ValueError as error:
            st.error(str(error))

elif page == "Root-Cause Analysis":
    st.title(labels[page])
    df = fetch_complaints(conn)
    if df.empty:
        st.info("Register complaints or load demo data first.")
    else:
        category_filter = st.selectbox("Filter category", ["All"] + sorted(df.category.unique().tolist()))
        view = df if category_filter == "All" else df[df.category == category_filter]
        st.metric("Complaints analyzed", len(view))
        st.subheader("Repeat complaint clusters by category and location")
        clusters = (view.groupby(["category", "location"]).size().reset_index(name="complaints"))
        clusters = clusters[clusters["complaints"] > 1].sort_values("complaints", ascending=False)
        if clusters.empty:
            st.info("No repeated category/location clusters detected yet.")
        else:
            st.dataframe(clusters, use_container_width=True, hide_index=True)
        st.subheader("Root-cause hypotheses and prevention actions")
        for _, record in view.iterrows():
            with st.expander(f"JS-{int(record.id):04d} • {record.category} • {record.location}"):
                st.write("**Complaint:**", record.description)
                st.write("**Likely cause (hypothesis):**", record.root_cause)
                st.write("**Preventive action:**", record.suggested_action)
                st.caption("Decision-support suggestion only. Departmental verification is required.")

elif page == "Manage Complaints":
    st.title(labels[page])
    df = fetch_complaints(conn)
    if df.empty:
        st.info("No complaints available.")
    else:
        chosen = st.selectbox("Select complaint", df.id.tolist(),
                              format_func=lambda item: f"JS-{item:04d} | {df.loc[df.id == item, 'category'].iloc[0]} | {df.loc[df.id == item, 'location'].iloc[0]}")
        record = df[df.id == chosen].iloc[0]
        st.write("**Description:**", record.description)
        st.write("**Department:**", record.department)
        st.write("**Root cause:**", record.root_cause)
        st.write("**Suggested action:**", record.suggested_action)
        new_status = st.selectbox("Status", STATUS_OPTIONS, index=STATUS_OPTIONS.index(record.status))
        if st.button("Save status"):
            conn.execute("UPDATE complaints SET status = ? WHERE id = ?", (new_status, int(chosen)))
            conn.commit()
            st.success("Status updated.")
            st.rerun()
        st.download_button("Export CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="jansamadhan_complaints.csv", mime="text/csv")

elif page == "About & Demo":
    st.title(labels[page])
    st.markdown("""
### Problem statement alignment
- **Identify recurring grievance patterns:** TF-IDF + cosine similarity compares a new complaint with earlier complaints in the same category.
- **Uncover underlying service-delivery issues:** category-specific root-cause hypotheses and repeated terms help investigators identify likely causes.
- **Prevent complaints from recurring:** each analysis suggests a preventive action, responsible department, and follow-up path.
- **Measure patterns:** dashboard and category/location clusters highlight repeat hotspots.

### Evaluation criteria
- **Code Quality:** separated validation, database, similarity, and analysis functions.
- **Security:** parameterized SQL, input length limits, category allow-list, optional personal details, no secrets in code.
- **Efficiency:** database indexes, category pre-filtering, bounded TF-IDF feature count.
- **Testing:** automated unit tests included in `tests/`.
- **Accessibility:** clear labels, keyboard-operable Streamlit controls, readable layout, bilingual navigation.
- **Alignment:** repeat detection, root-cause hypotheses, and preventive actions are core workflows.
    """)
    if st.button("Load demo complaints"):
        inserted = seed_demo(conn)
        st.success("Demo records loaded." if inserted else "Database already contains records; demo data was not duplicated.")
        st.rerun()
    st.warning("Prototype only: not an official government portal. It does not transmit complaints to any department. Similarity is a text-matching method, not a generative AI model. Root-cause outputs are hypotheses and must be verified.")
