
import streamlit as st
import numpy as np
import pickle
import html
import tensorflow as tf
from keras.utils import pad_sequences

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Next Word Prediction",
    page_icon="✨",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #0b1020;
    color: #f1f5f9;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 850px;
    padding-top: 3rem;
}

h1 {
    font-size: 40px !important;
    font-weight: 800 !important;
    background: linear-gradient(90deg, #a78bfa, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #94a3b8;
    font-size: 16px;
    margin-bottom: 35px;
}

.stTextArea textarea {
    background: #151d33 !important;
    color: white !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
}

.stTextArea textarea:focus {
    border: 1px solid #8b5cf6 !important;
}

.stButton button {
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
    font-size: 16px;
    width: 100%;
}

.stButton button:hover {
    border: 1px solid #a78bfa;
    color: white;
}

.result-box {
    background: linear-gradient(135deg, #171d36, #172b49);
    border: 1px solid #6850a9;
    border-radius: 14px;
    padding: 25px;
    margin-top: 15px;
    color: #f1f5f9;
    font-size: 19px;
    line-height: 1.8;
}

.result-heading {
    color: #c4b5fd;
    font-size: 20px;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    margin-top: 55px;
}

div[data-testid="stSlider"] {
    padding-top: 5px;
}

hr {
    border-color: #26334d;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD FILES ----------------

@st.cache_resource
def load_resources():

    model = tf.keras.models.load_model(
        "lstm_model.h5",
        compile=False
    )

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, max_len


try:
    model, tokenizer, max_len = load_resources()
    model_loaded = True

except Exception as e:
    model_loaded = False
    st.error(f"Model loading error: {e}")


# ---------------- GENERATE TEXT ----------------

def generate_sentence(seed_text, num_words):

    result = seed_text.strip()

    for _ in range(num_words):

        token_list = tokenizer.texts_to_sequences([result])[0]

        if not token_list:
            break

        token_list = token_list[-(max_len - 1):]

        padded_sequence = pad_sequences(
            [token_list],
            maxlen=max_len - 1,
            padding="pre"
        )

        prediction = model.predict(
            padded_sequence,
            verbose=0
        )

        predicted_index = int(np.argmax(prediction, axis=-1)[0])

        output_word = None

        for word, index in tokenizer.word_index.items():
            if index == predicted_index:
                output_word = word
                break

        if output_word is None:
            break

        result += " " + output_word

    return result


# ---------------- MAIN UI ----------------

st.markdown(
    "<h1 style='text-align:center;'>✨ Next Word Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='subtitle' style='text-align:center;'>"
    "AI-powered text generation using LSTM Neural Networks"
    "</p>",
    unsafe_allow_html=True
)

if model_loaded:

    st.markdown(
        "<p style='text-align:center;color:#4ade80;font-size:13px;'>"
        "● MODEL LOADED SUCCESSFULLY"
        "</p>",
        unsafe_allow_html=True
    )

    st.markdown("### Enter your starting text")

    user_input = st.text_area(
        "Your text",
        placeholder="Example: Artificial intelligence is changing...",
        height=130,
        label_visibility="collapsed"
    )

    st.markdown("### Generation settings")

    num_words = st.slider(
        "Number of words to generate",
        min_value=1,
        max_value=10,
        value=1
    )

    if st.button("✨ Generate Text"):

        if user_input.strip():

            with st.spinner("Generating text..."):

                try:
                    generated_text = generate_sentence(
                        user_input,
                        num_words
                    )

                    st.session_state["generated_text"] = generated_text

                except Exception as e:
                    st.error(f"Prediction failed: {e}")

        else:
            st.warning("Please enter some text first.")

    # ---------------- OUTPUT ----------------

    if "generated_text" in st.session_state:

        st.markdown("---")

        st.markdown(
            "<p class='result-heading'>✨ Generated Result</p>",
            unsafe_allow_html=True
        )

        safe_text = html.escape(
            st.session_state["generated_text"]
        )

        st.markdown(
            f'<div class="result-box">{safe_text}</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:
            st.button(
                "📋 Copy Text",
                on_click=lambda: st.toast("Use the result below to copy your text."),
                use_container_width=True
            )

        with col2:
            if st.button("🗑️ Clear Result", use_container_width=True):
                del st.session_state["generated_text"]
                st.rerun()

        st.caption(
            f"Total words: {len(st.session_state['generated_text'].split())}"
        )

else:
    st.warning("Unable to load the model. Check your model and pickle files.")

# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    Built with ❤️ using Python, TensorFlow & Streamlit
    <br><br>
    Next Word Prediction | LSTM Deep Learning Project
</div>
""", unsafe_allow_html=True)
