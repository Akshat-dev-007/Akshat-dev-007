import numpy as np
import pandas as pd
from flask import Flask, render_template, request
import pickle
import requests
import os
import google.generativeai as genai

# ✅ Configure Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Load data
popular_df = pickle.load(open('popular.pkl', 'rb'))
pt = pickle.load(open('pt.pkl', 'rb'))
books = pickle.load(open('books.pkl', 'rb'))
similarity_scores = pickle.load(open('similarity_scores.pkl', 'rb'))

app = Flask(__name__)

# --- Fetch book info from Google Books API ---
def fetch_book_info(title):
    try:
        url = f"https://www.googleapis.com/books/v1/volumes?q=intitle:{title}"
        response = requests.get(url)
        data = response.json()

        if "items" not in data:
            return {"summary": "Summary not available", "cover": None, "authors": None}

        book = data["items"][0]["volumeInfo"]
        summary = book.get("description", "Summary not available")
        cover = book.get("imageLinks", {}).get("thumbnail")
        authors = ", ".join(book.get("authors", []))

        return {
            "summary": summary,
            "cover": cover,
            "authors": authors
        }
    except:
        return {"summary": "Summary not available", "cover": None, "authors": None}


# --- Gemini LLM for “Why You Should Read” ---
def generate_why_read(title, summary):
    prompt = f"""
    The book is titled "{title}".
    Here is the summary: {summary}

    In 2-3 engaging sentences, explain why someone should read this book.
    """
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        print("LLM error:", e)
        return "Why you should read it: Not available right now."





@app.route('/')
def index():
    return render_template('index.html',
                           book_name=list(popular_df['Book-Title'].values),
                           author=list(popular_df['Book-Author'].values),
                           image=list(popular_df['Image-URL-M'].values),
                           votes=list(popular_df['num_ratings'].values),
                           ratings=list(popular_df['avg_ratings'].values)
                           )


@app.route('/recommend')
def recommend_ui():
    return render_template('recommend.html')


@app.route('/recommend_books', methods=['POST'])
def recommend():
    user_input = request.form.get('user_input')

    # fetch index of book_name
    index = np.where(pt.index == user_input)[0][0]
    distances = similarity_scores[index]

    # find 5 most similar books
    similar_items = sorted(list(enumerate(distances)), key=lambda x: x[1], reverse=True)[1:6]

    data = []
    for i in similar_items:
        temp_df = books[books['Book-Title'] == pt.index[i[0]]].drop_duplicates('Book-Title')
        title = temp_df['Book-Title'].values[0]
        author = temp_df['Book-Author'].values[0]
        image = temp_df['Image-URL-M'].values[0]

        # Fetch from Google Books
        extra_info = fetch_book_info(title)
        summary = extra_info["summary"]
        api_cover = extra_info["cover"] if extra_info["cover"] else image
        why_read = generate_why_read(title, summary)

        data.append({
            "title": title,
            "author": author,
            "image": api_cover,
            "summary": summary,
            "why_read": why_read
        })

    print(data)
    return render_template('recommend.html', data=data)


if __name__ == '__main__':
    # ✅ Quick Gemini test
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content("Give me 1 reason to read Harry Potter")
    print("Gemini test output:", response.text)

    app.run(debug=True)
