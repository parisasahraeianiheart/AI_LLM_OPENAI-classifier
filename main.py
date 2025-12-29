from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from openai import OpenAI
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb


# Load pretrained BERT-based embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

titles = [
    "50% off plumbing inspection",
    "Emergency water heater repair",
    "Holiday HVAC promotion"
]

# Generate dense semantic embeddings
embeddings = model.encode(titles)



X = embeddings
y = ["promo", "repair", "promo"]  # ad categories

X_train, X_test, y_train, y_test = train_test_split(X, y)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

preds = clf.predict(X_test)



similarity_matrix = cosine_similarity(embeddings)

# Find highly similar titles
similar_pairs = similarity_matrix > 0.85


kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(embeddings)


client = OpenAI()

prompt = """
Clean and normalize this advertisement title:
"🔥 EMERGENCY!!! Water Heater FIX ASAP 🔥"
Return a clean professional title.
"""

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": prompt}]
)

clean_title = response.choices[0].message.content

prompt = """
Extract entities from this ad title:
"Emergency water heater repair in Los Angeles"
Return JSON with service, location, urgency.
"""

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": prompt}]
)

prompt = """
Classify this ad title into one category:
['Plumbing', 'HVAC', 'Electrical', 'General']

Title: "Same-day drain cleaning service"
"""

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": prompt}]
)

prompt = """
Summarize key insights for stakeholders:

- Plumbing ads convert 22% higher on weekends
- Emergency services outperform promos by 18%
- Short titles perform better on mobile
"""

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": prompt}]
)


X = df[[
    "historical_demand",
    "day_of_week",
    "seasonality",
    "inventory_level",
    "ad_length"
]]
y = df["future_demand"]

model = xgb.XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05
)

model.fit(X, y)

rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X, y)
