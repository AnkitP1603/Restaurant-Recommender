import streamlit as st
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ========== Load Data ==========
@st.cache_resource
def load_data():
    item_sim_df = joblib.load("item_sim_df.pkl")
    cf_preds_df = joblib.load("cf_preds_df.pkl")
    user_index = joblib.load("user_index.pkl")
    restaurant_index = joblib.load("restaurant_index.pkl")
    philadelphia_data = pd.read_csv("philadelphia_data.csv")
    cosine_sim = joblib.load("cosine_sim.pkl")
    philadelphia_final = pd.read_csv("philadelphia_final.csv", index_col=0)
    indices = pd.read_csv("indices.csv", index_col=0).squeeze("columns")
    
    return item_sim_df, user_index, restaurant_index, cf_preds_df, philadelphia_data, cosine_sim, philadelphia_final, indices

item_sim_df, user_index, restaurant_index, cf_preds_df, philadelphia_data, cosine_sim, philadelphia_final, indices = load_data()


# ========== Hybrid CF Function ==========
def hybrid_cf_recommender(
    input_user=None,
    input_restaurants=None,
    top_n=10,
    item_weight=0.5,
    user_weight=0.5,
    top_k_users=50
):
    """
    Memory-efficient hybrid collaborative filtering recommender.
    Combines user-based CF and item-based CF dynamically.
    """
    item_score = pd.Series(dtype=float)
    user_score = pd.Series(dtype=float)

    # Item-based CF
    if input_restaurants:
        if isinstance(input_restaurants, str):
            input_restaurants = [input_restaurants]
        for r in input_restaurants:
            if r in cf_preds_df.columns:
                # similarity with other restaurants
                sim_scores = item_sim_df[r]
                sim_scores = sim_scores[sim_scores > 0]
                # weighted by predicted ratings
                score = cf_preds_df.loc[input_user, sim_scores.index] * sim_scores
                item_score = item_score.add(score, fill_value=0)
        item_score = item_score.drop(input_restaurants, errors='ignore')

    # User-based CF
    if input_user in cf_preds_df.index:
        # cosine similarity between users (on-the-fly)
        user_vector = cf_preds_df.loc[input_user].values.reshape(1, -1)
        similarities = cosine_similarity(cf_preds_df.values, user_vector).flatten()
        top_users_idx = np.argsort(similarities)[-top_k_users-1:-1]  # exclude self
        top_similarities = similarities[top_users_idx]
        top_users = cf_preds_df.index[top_users_idx]

        # weighted average of similar users' ratings
        user_score = (cf_preds_df.loc[top_users].T * top_similarities).sum(axis=1) / top_similarities.sum()

    # Combine
    if not item_score.empty or not user_score.empty:
        combined_score = pd.Series(dtype=float)
        for r in set(item_score.index).union(user_score.index):
            combined_score[r] = item_weight * item_score.get(r, 0) + user_weight * user_score.get(r, 0)
        return combined_score.sort_values(ascending=False).head(top_n)

    return pd.Series([], dtype=float)


def content_based_recommendations(name, cosine_sim=cosine_sim):
    recommended_restaurants = []
    idx = indices[indices == name].index[0]
    score_series = pd.Series(cosine_sim[idx]).sort_values(ascending=False)
    top_10_indexes = list(score_series.iloc[1:11].index)
    for i in top_10_indexes:
        recommended_restaurants.append(list(philadelphia_final.index)[i])
    return recommended_restaurants


# ========== Streamlit UI ==========
st.set_page_config(page_title="Restaurant Recommender", page_icon="🍽️", layout="centered")

st.title("🍽️ Restaurant Recommender — Hybrid CF")
st.caption("Choose between **Collaborative Filtering** or **Content-Based** recommendations.")

mode = st.radio("Select Recommendation Type:", ["Collaborative (Hybrid CF)", "Content-Based"], horizontal=True)

if mode == "Collaborative (Hybrid CF)":
    st.subheader("Hybrid Collaborative Filtering")

    input_user = st.selectbox("Select User ID:", user_index)
    user_restaurants = philadelphia_data.loc[
        philadelphia_data['user_id'] == input_user, 'business_id'
    ].tolist()

    st.write(f"User has rated/liked **{len(user_restaurants)}** restaurants.")

    extra_restaurants = st.multiselect(
        "Add extra restaurants (optional):",
        restaurant_index,
        help="Optionally select more restaurants this user might like."
    )

    all_input_restaurants = list(set(user_restaurants + extra_restaurants))
    top_n = st.slider("Number of recommendations:", 5, 20, 10)
    item_weight = st.slider("Item-based weight:", 0.0, 1.0, 0.5)
    user_weight = 1.0 - item_weight

    if st.button("Generate Collaborative Recommendations"):
        with st.spinner("Computing hybrid recommendations..."):
            recs = hybrid_cf_recommender(
                input_user=input_user,
                input_restaurants=all_input_restaurants,
                top_n=top_n,
                item_weight=item_weight,
                user_weight=user_weight
            )

        if not recs.empty:
            rec_df = recs.reset_index()
            rec_df.columns = ["Restaurant_ID", "Score"]
            id_to_name = philadelphia_data.drop_duplicates(subset='business_id').set_index('business_id')['name'].to_dict()
            rec_df["Restaurant_Name"] = rec_df["Restaurant_ID"].map(id_to_name)
            rec_df = rec_df[["Restaurant_Name", "Restaurant_ID", "Score"]]
            st.dataframe(rec_df)
        else:
            st.warning("No recommendations could be generated for this input.")


# --- Content-Based Mode ---
elif mode == "Content-Based":
    st.subheader("Content-Based Recommendations")

    restaurant_name = st.selectbox("Select a restaurant:", list(indices))
    if st.button("Generate Content-Based Recommendations"):
        with st.spinner("Finding similar restaurants..."):
            recs = content_based_recommendations(restaurant_name)
        st.success(f"Top 10 restaurants similar to **{restaurant_name}**:")
        st.write(recs)