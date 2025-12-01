import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
from bs4 import BeautifulSoup
import requests
import pickle
from datetime import date, datetime

# load the nlp model and tfidf vectorizer from disk
filename = 'nlp_model.pkl'
clf = pickle.load(open(filename, 'rb'))
vectorizer = pickle.load(open('tranform.pkl','rb'))

# converting list of string to list (eg. "["abc","def"]" to ["abc","def"])
def convert_to_list(my_list):
    my_list = my_list.split('","')
    my_list[0] = my_list[0].replace('["','')
    my_list[-1] = my_list[-1].replace('"]','')
    return my_list

# convert list of numbers to list (eg. "[1,2,3]" to [1,2,3])
def convert_to_list_num(my_list):
    my_list = my_list.split(',')
    my_list[0] = my_list[0].replace("[","")
    my_list[-1] = my_list[-1].replace("]","")
    return my_list

def get_suggestions():
    data = pd.read_csv('main_data.csv')
    return list(data['movie_title'].str.capitalize())

app = Flask(__name__)

@app.route("/")
@app.route("/home")
def home():
    suggestions = get_suggestions()
    return render_template('home.html', suggestions=suggestions)

@app.route("/populate-matches", methods=["POST"])
def populate_matches():
    res = json.loads(request.get_data("data"))
    movies_list = res['movies_list']

    movie_cards = {
        "https://image.tmdb.org/t/p/original" + movies_list[i]['poster_path']
        if movies_list[i]['poster_path'] else "/static/movie_placeholder.jpeg":
        [
            movies_list[i]['title'],
            movies_list[i]['original_title'],
            movies_list[i]['vote_average'],
            datetime.strptime(movies_list[i]['release_date'], '%Y-%m-%d').year
            if movies_list[i]['release_date'] else "N/A",
            movies_list[i]['id']
        ]
        for i in range(len(movies_list))
    }

    return render_template('recommend.html', movie_cards=movie_cards)


@app.route("/recommend", methods=["POST"])
def recommend():

    # ------- FORM DATA -------- #
    form = request.form
    title = form.get('title', '')
    imdb_id = form.get('imdb_id', '')
    poster = form.get('poster', '')
    genres = form.get('genres', '')
    overview = form.get('overview', '')
    vote_average = form.get('rating', '')
    vote_count = form.get('vote_count', '')
    release_date = form.get('release_date', '')
    rel_date = form.get('rel_date', '')
    runtime = form.get('runtime', '')
    status = form.get('status', '')

    def safe_list(val):
        return convert_to_list(val) if val else []

    def safe_list_num(val):
        return convert_to_list_num(val) if val else []

    cast_ids = safe_list_num(form.get('cast_ids'))
    cast_names = safe_list(form.get('cast_names'))
    cast_chars = safe_list(form.get('cast_chars'))
    cast_bdays = safe_list(form.get('cast_bdays'))
    cast_bios = safe_list(form.get('cast_bios'))
    cast_places = safe_list(form.get('cast_places'))
    cast_profiles = safe_list(form.get('cast_profiles'))

    rec_movies = safe_list(form.get('rec_movies'))
    rec_movies_org = safe_list(form.get('rec_movies_org'))
    rec_posters = safe_list(form.get('rec_posters'))
    rec_ids = safe_list_num(form.get('rec_ids'))
    rec_year = safe_list_num(form.get('rec_year'))
    rec_vote = safe_list_num(form.get('rec_vote'))

    # Fix cast bios and characters
    for i in range(len(cast_bios)):
        cast_bios[i] = cast_bios[i].replace(r'\n', '\n').replace(r'\"', '\"')
    for i in range(len(cast_chars)):
        cast_chars[i] = cast_chars[i].replace(r'\n', '\n').replace(r'\"', '\"')

    # movie cards
    movie_cards = {}
    for i in range(min(len(rec_posters), len(rec_movies), len(rec_movies_org), len(rec_vote), len(rec_year), len(rec_ids))):
        movie_cards[rec_posters[i]] = [
            rec_movies[i],
            rec_movies_org[i],
            rec_vote[i],
            rec_year[i],
            rec_ids[i]
        ]

    # cast dicts
    casts = {}
    cast_details = {}
    for i in range(min(len(cast_names), len(cast_ids), len(cast_profiles))):
        casts[cast_names[i]] = [
            cast_ids[i],
            cast_chars[i] if i < len(cast_chars) else "",
            cast_profiles[i]
        ]

    for i in range(min(len(cast_names), len(cast_ids), len(cast_profiles), len(cast_bdays), len(cast_places), len(cast_bios))):
        cast_details[cast_names[i]] = [
            cast_ids[i],
            cast_profiles[i],
            cast_bdays[i],
            cast_places[i],
            cast_bios[i]
        ]

    # -------- IMDb SCRAPING (FIXED VERSION) -------- #
    movie_reviews = {}
    movie_rel_date = ""
    curr_date = ""

    if imdb_id and imdb_id.lower() not in ["none", "null", "undefined", ""]:

        try:
            headers = {"User-Agent": "Mozilla/5.0"}

            page = requests.get(
                f"https://www.imdb.com/title/{imdb_id}/reviews",
                headers=headers
            )
            soup = BeautifulSoup(page.text, "lxml")
            soup_result = soup.find_all("div", {"class": "text show-more__control"})

            reviews_list = []
            reviews_status = []

            for reviews in soup_result:
                text = reviews.get_text(strip=True)
                if text:
                    reviews_list.append(text)
                    movie_vector = vectorizer.transform([text])
                    pred = clf.predict(movie_vector)[0]
                    reviews_status.append("Positive" if pred  == 1 else "Negative")

            movie_reviews = {
                reviews_list[i]: reviews_status[i] for i in range(len(reviews_list))
            }

        except Exception as e:
            print("IMDb scraping error:", e)
            movie_reviews = {}

        # Dates
        if rel_date:
            today = str(date.today())
            curr_date = datetime.strptime(today, '%Y-%m-%d')
            movie_rel_date = datetime.strptime(rel_date, '%Y-%m-%d')

    # -------- RENDER -------- #
    return render_template(
        'recommend.html',
        title=title,
        poster=poster,
        overview=overview,
        vote_average=vote_average,
        vote_count=vote_count,
        release_date=release_date,
        movie_rel_date=movie_rel_date,
        curr_date=curr_date,
        runtime=runtime,
        status=status,
        genres=genres,
        movie_cards=movie_cards,
        reviews=movie_reviews,
        casts=casts,
        cast_details=cast_details
    )


if __name__ == '__main__':
    app.run(debug=True)