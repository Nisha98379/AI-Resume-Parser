from flask import Flask, render_template, request
import PyPDF2
from sklearn.feature_extraction.text import CountVectorizer # type: ignore
from sklearn.metrics.pairwise import cosine_similarity # type: ignore

app = Flask(__name__)

# 🔹 Extract text from PDF
def extract_text(file):
    pdf = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf.pages:
        text += page.extract_text()
    return text

# 🔹 Calculate similarity
def calculate_similarity(resume, job):
    cv = CountVectorizer()
    vectors = cv.fit_transform([resume, job]).toarray()
    score = cosine_similarity([vectors[0]], [vectors[1]])[0][0]
    return round(score * 100, 2)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/match', methods=['POST'])
def match():
    file = request.files['resume']
    job_desc = request.form['job_desc']

    resume_text = extract_text(file)
    score = calculate_similarity(resume_text, job_desc)

    return render_template('index.html', score=score)

if __name__ == '__main__':
    app.run(debug=True)