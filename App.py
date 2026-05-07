import streamlit as st
import pdfplumber
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="centered")
SKILL_KEYWORDS = [
    "python", "java", "sql", "excel", "power bi", "tableau", "pandas", "numpy",
    "scikit-learn", "machine learning", "data analysis", "data cleaning",
    "statistics", "tensorflow", "pytorch", "matplotlib", "seaborn",
    "flask", "django", "git", "api", "dashboard", "deep learning"
]

def extract_text_from_pdf(pdf_file):
    text = ""
    try:
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + " "
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
    return text.strip()
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
def extract_skills(text, skill_list):
    found_skills = []
    for skill in skill_list:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text):
            found_skills.append(skill)
    return sorted(list(set(found_skills)))
def get_similarity_score(resume_text, job_desc_text):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectors = vectorizer.fit_transform([resume_text, job_desc_text])
    similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return round(similarity * 100, 2)
def calculate_final_score(similarity_score, matched_skills, jd_skills):
    if len(jd_skills) == 0:
        skill_score = 0
    else:
        skill_score = (len(matched_skills) / len(jd_skills)) * 100

    final_score = (0.4 * similarity_score) + (0.6 * skill_score)
    return round(skill_score, 2), round(final_score, 2)
def generate_suggestion(final_score, missing_skills):
    if final_score >= 75:
        return "Excellent match. Your resume is strongly aligned with the job description."
    elif final_score >= 50:
        return "Good match. Add a few more relevant skills and project terms to improve alignment."
    else:
        if missing_skills:
            return "Low match. Try adding relevant skills, tools, and project experience that genuinely match the job description."
        return "Low match. Improve your resume with more role-specific content."
st.title("📄 AI Resume Analyzer")
st.markdown("### Analyze your resume against a job description")
resume_file = st.file_uploader("📂 Upload Resume (PDF)", type=["pdf"])
job_description = st.text_area("📝 Paste Job Description", height=180)
if st.button("🚀 Analyze Resume"):
    if not resume_file:
        st.warning("Please upload your resume PDF.")
    elif not job_description.strip():
        st.warning("Please paste the job description.")
    else:
        resume_text_raw = extract_text_from_pdf(resume_file)

        if not resume_text_raw:
            st.error("Could not extract text from the uploaded PDF.")
        else:
            resume_text = clean_text(resume_text_raw)
            job_desc_text = clean_text(job_description)

            similarity_score = get_similarity_score(resume_text, job_desc_text)

            resume_skills = extract_skills(resume_text, SKILL_KEYWORDS)
            jd_skills = extract_skills(job_desc_text, SKILL_KEYWORDS)

            matched_skills = sorted(list(set(resume_skills) & set(jd_skills)))
            missing_skills = sorted(list(set(jd_skills) - set(resume_skills)))

            skill_score, final_score = calculate_final_score(
                similarity_score, matched_skills, jd_skills
            )
            suggestion = generate_suggestion(final_score, missing_skills)

            st.markdown("---")
            st.subheader("📊 Final Match Score")
            st.success(f"Your resume matches **{final_score}%** with the job description")
            st.progress(min(int(final_score), 100))

            st.subheader("🧠 Similarity Score")
            st.write(f"{similarity_score}%")

            st.subheader("🛠 Skill Match Score")
            st.write(f"{skill_score}%")

            st.subheader("✅ Matched Skills")
            if matched_skills:
                for skill in matched_skills:
                    st.write(f"✔️ {skill}")
            else:
                st.write("No strong matched skills found.")

            st.subheader("❌ Missing Skills")
            if missing_skills:
                for skill in missing_skills:
                    st.write(f"❌ {skill}")
            else:
                st.write("No major skills missing.")

            st.subheader("💡 Suggestions")
            st.info(suggestion)

            with st.expander("📄 Extracted Resume Text Preview"):
                st.write(resume_text_raw[:2000])
st.markdown("---")
st.caption("Built with Python, Streamlit, pdfplumber, TF-IDF, cosine similarity, and skill-based matching.")