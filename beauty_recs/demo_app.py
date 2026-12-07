from __future__ import annotations

import argparse
import sys
from pathlib import Path

import streamlit as st

from beauty_recs.pipeline import load_index


@st.cache_resource
def get_index(artifact_dir: str):
    return load_index(Path(artifact_dir))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", default="artifacts/latest")
    args, _ = parser.parse_known_args(sys.argv[1:])
    index = get_index(args.artifact_dir)

    st.set_page_config(page_title="Beauty product recommendations")
    st.title("Beauty product recommendations")
    st.caption("Local CPU demo · sparse content retrieval with train-only popularity fallback")
    mode = st.radio("Explore", ("Related products", "Personalized recommendations"))
    count = st.slider("Number of recommendations", 3, 20, 8)
    if mode == "Related products":
        seed = st.text_input("Seed product ID (parent_asin)", value=index.item_ids[0])
        if st.button("Find related products"):
            results = index.similar_items(seed, count)
            if not results:
                st.info("No catalog candidates are available.")
            for row in results:
                st.write(f"**{row['title']}** · `{row['item_id']}` · score {row['score']:.4f}")
                st.caption(row["reason"])
                if row["cold_start_reason"]:
                    st.caption(f"Fallback: {row['cold_start_reason']}")
    else:
        user = st.text_input("User ID (unknown IDs receive a cold-start fallback)")
        model = st.selectbox(
            "Recommendation model",
            ("content", "hybrid", "collaborative", "recency", "popularity"),
        )
        if st.button("Recommend") and user:
            results = index.recommend(user, count, model=model)
            for row in results:
                st.write(f"**{row['title']}** · `{row['item_id']}` · score {row['score']:.4f}")
                st.caption(row["reason"])
                if row["cold_start_reason"]:
                    st.caption(f"Fallback: {row['cold_start_reason']}")


if __name__ == "__main__":
    main()
