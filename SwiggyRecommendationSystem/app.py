import streamlit as st
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Swiggy Restaurant Recommendation System",
    layout="wide"
)

st.title("🍽 Swiggy Restaurant Recommendation System")

st.write(
    "Get restaurant recommendations based on **city, cuisines, rating, and cost**. "
    "The model uses cleaned Swiggy data, One-Hot Encoding and cosine similarity."
)

# -----------------------------
# LOAD DATA & ENCODER (ONE TIME)
# -----------------------------
@st.cache_data
def load_data():
    df_clean = pd.read_csv("cleaned_data.csv")
    df_enc = pd.read_csv("encoded_data.csv")
    return df_clean, df_enc

@st.cache_resource
def load_encoder():
    with open("encoder.pkl", "rb") as f:
        encoder = pickle.load(f)
    return encoder

df_clean, df_enc = load_data()
encoder = load_encoder()

# Make sure numeric columns are correct types
for col in ["rating", "rating_count", "cost"]:
    df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
    df_enc[col] = pd.to_numeric(df_enc[col], errors="coerce")

# -----------------------------
# SIDEBAR – USER INPUTS
# -----------------------------
st.sidebar.header("User Preferences")

# 1️⃣ CITY SELECTION
city_list = sorted(df_clean["city"].dropna().unique().tolist())
city = st.sidebar.selectbox("Select City", city_list)

# 2️⃣ DYNAMIC CUISINES BASED ON CITY
#    Only show cuisines that actually exist in this city
city_cuisine_series = (
    df_clean.loc[df_clean["city"] == city, "cuisine"]
    .dropna()
    .astype(str)
)

if not city_cuisine_series.empty:
    # Many rows may contain "Indian, Chinese" etc.
    # Split by comma, strip spaces, get unique cuisines
    exploded = city_cuisine_series.str.split(",").explode()
    exploded = exploded.str.strip()
    all_cuisines_city = sorted(
        exploded[(exploded != "") & exploded.notna()].unique().tolist()
    )
else:
    all_cuisines_city = []

selected_cuisines = st.sidebar.multiselect(
    "Select Cuisine(s) in this city (leave empty for any cuisine)",
    options=all_cuisines_city,
    default=[]
)

# 3️⃣ RATING SLIDER
rating_min = float(df_clean["rating"].min())
rating_max = float(df_clean["rating"].max())
rating_input = st.sidebar.slider(
    "Minimum Rating",
    min_value=round(rating_min, 2),
    max_value=round(rating_max, 2),
    value=round((rating_min + rating_max) / 2, 2)
)

# 4️⃣ COST SLIDER
cost_min = int(df_clean["cost"].min())
cost_max = int(df_clean["cost"].max())
cost_input = st.sidebar.slider(
    "Maximum Cost",
    min_value=cost_min,
    max_value=cost_max,
    value=cost_max
)

# 5️⃣ NUMBER OF RECOMMENDATIONS
top_n = st.sidebar.slider(
    "Number of Recommendations",
    min_value=3,
    max_value=10,
    value=5
)

# -----------------------------
# RECOMMENDATION LOGIC
# -----------------------------
if st.sidebar.button("Recommend"):
    # 1) BASIC FILTERS – CITY, RATING, COST
    mask = (
        (df_clean["city"] == city) &
        (df_clean["rating"] >= rating_input) &
        (df_clean["cost"] <= cost_input)
    )

    # 2) CUISINE FILTER – ONLY from the selected city list
    if selected_cuisines:
        cuisine_mask = False
        for c in selected_cuisines:
            # Use contains because some rows have multiple cuisines in one string
            cuisine_mask = cuisine_mask | df_clean["cuisine"].str.contains(
                c, case=False, na=False
            )
        mask = mask & cuisine_mask

    subset_clean = df_clean[mask]

    if subset_clean.empty:
        st.warning(
            f"No restaurants found in **{city}** for the selected filters. "
            f"Try lowering minimum rating, increasing maximum cost, or selecting fewer cuisines."
        )
    else:
        # Indices of matching rows
        subset_idx = subset_clean.index

        # Same subset from encoded data
        subset_enc = df_enc.loc[subset_idx].reset_index(drop=True)
        subset_clean = subset_clean.reset_index(drop=True)

        # 3) BUILD USER VECTOR FOR COSINE SIMILARITY
        # For encoder, we still need one city & one cuisine string
        if selected_cuisines:
            cuisine_for_encoding = selected_cuisines[0]    # first chosen cuisine
        else:
            # If none selected, use most common cuisine in this city subset
            cuisine_for_encoding = subset_clean["cuisine"].mode()[0]

        input_cat_df = pd.DataFrame(
            [[city, cuisine_for_encoding]],
            columns=["city", "cuisine"]
        )
        encoded_cat = encoder.transform(input_cat_df).toarray()
        cat_feature_names = encoder.get_feature_names_out(["city", "cuisine"])
        df_cat_input = pd.DataFrame(encoded_cat, columns=cat_feature_names)

        # numeric part: rating (from user), rating_count (median of subset), cost (from user)
        rating_count_median = float(subset_clean["rating_count"].median())
        df_num_input = pd.DataFrame(
            [[rating_input, rating_count_median, cost_input]],
            columns=["rating", "rating_count", "cost"]
        )

        # Combine numeric + categorical, align with encoded_data columns
        df_input_full = pd.concat([df_num_input, df_cat_input], axis=1)
        df_input_full = df_input_full[df_enc.columns]  # same order & columns

        # 4) COSINE SIMILARITY ON FILTERED SUBSET (FAST + RELEVANT)
        similarity_scores = cosine_similarity(df_input_full, subset_enc)[0]

        n = min(top_n, len(subset_clean))
        top_local_idx = similarity_scores.argsort()[-n:][::-1]
        results = subset_clean.iloc[top_local_idx]

        # -----------------------------
        # DISPLAY RESULTS
        # -----------------------------
        st.subheader("Top Restaurant Recommendations")

        st.write(
            f"Showing **{len(results)}** restaurants out of **{len(subset_clean)}** "
            f"matching your filters in **{city}**."
        )

        display_cols = ["name", "city", "rating", "cost", "cuisine", "address"]
        existing_cols = [c for c in display_cols if c in results.columns]

        st.table(results[existing_cols].reset_index(drop=True))
