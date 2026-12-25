
import streamlit as st
import numpy as np
import joblib

from PIL import Image
from streamlit_drawable_canvas import st_canvas


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="wide"
)


# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
    color: #4F8BF9;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: gray;
}

.result-box {
    padding: 25px;
    border-radius: 15px;
    background-color: #e8f0fe;
    text-align: center;
    margin-top: 15px;
}

.prediction {
    font-size: 75px;
    font-weight: bold;
    color: #1565C0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# TITLE
# --------------------------------

st.markdown(
    '<div class="main-title">✍️ Handwritten Digit Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Draw a digit from 0 to 9 and let the SVM model recognize it.</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------
# LOAD MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("mnist_svm_model.pkl")


try:
    model = load_model()

except FileNotFoundError:
    st.error("Model file not found. Keep mnist_svm_model.pkl in the project folder.")
    st.stop()


# --------------------------------
# SESSION STATE
# --------------------------------

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "message" not in st.session_state:
    st.session_state.message = None

if "message_type" not in st.session_state:
    st.session_state.message_type = None


# --------------------------------
# PREDICTION MESSAGE AREA
# --------------------------------

prediction_area = st.empty()


# --------------------------------
# TWO COLUMN LAYOUT
# --------------------------------

left_col, right_col = st.columns([1, 1], gap="large")


# --------------------------------
# LEFT SIDE - DRAWING CANVAS
# --------------------------------

with left_col:

    st.subheader("🎨 Draw Your Digit")

    st.caption("Use your mouse to draw a digit between 0 and 9.")

    canvas_result = st_canvas(
    fill_color="rgba(0, 0, 0, 0)",
    stroke_width=18,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    return_image_data=True,
    key=f"canvas_{st.session_state.canvas_key}"
)

    st.write("")

    button_col1, button_col2 = st.columns(2)

    with button_col1:
        predict_button = st.button(
            "🔍 Predict",
            use_container_width=True
        )

    with button_col2:
        clear_button = st.button(
            "🧹 Clear",
            use_container_width=True
        )


# --------------------------------
# IMAGE PREPROCESSING
# --------------------------------

def preprocess_image(image_data):

    image = Image.fromarray(
        image_data.astype("uint8")
    )

    image = image.convert("L")

    image_array = np.array(image)

    # Remove very low intensity pixels
    image_array[image_array < 30] = 0

    coordinates = np.argwhere(image_array > 0)

    if len(coordinates) == 0:
        return None

    # Find digit boundaries
    y_min, x_min = coordinates.min(axis=0)
    y_max, x_max = coordinates.max(axis=0)

    cropped = image.crop((
        x_min,
        y_min,
        x_max + 1,
        y_max + 1
    ))

    # Resize digit
    cropped.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Create 28x28 black image
    final_image = Image.new(
        "L",
        (28, 28),
        0
    )

    # Center digit
    x_position = (28 - cropped.width) // 2
    y_position = (28 - cropped.height) // 2

    final_image.paste(
        cropped,
        (x_position, y_position)
    )

    # Normalize
    data = np.array(final_image) / 255.0

    # Flatten
    data = data.reshape(1, 784)

    return data, final_image


# --------------------------------
# BASIC DRAWING VALIDATION
# --------------------------------

def is_valid_digit(image):

    data = np.array(image)

    coordinates = np.argwhere(data > 0)

    if len(coordinates) < 15:
        return False

    y_min, x_min = coordinates.min(axis=0)
    y_max, x_max = coordinates.max(axis=0)

    height = y_max - y_min + 1
    width = x_max - x_min + 1

    if height < 5 or width < 2:
        return False

    return True


# --------------------------------
# CLEAR CANVAS
# --------------------------------

if clear_button:

    st.session_state.canvas_key += 1
    st.session_state.prediction = None
    st.session_state.message = None
    st.session_state.message_type = None

    st.rerun()


# --------------------------------
# PREDICTION
# --------------------------------

if predict_button:

    st.session_state.prediction = None

    if canvas_result.image_data is None:

        st.session_state.message = (
            "Please draw a digit first!"
        )

        st.session_state.message_type = "error"

    else:

        result = preprocess_image(
            canvas_result.image_data
        )

        if result is None:

            st.session_state.message = (
                "Please draw a digit first!"
            )

            st.session_state.message_type = "error"

        else:

            input_data, processed_image = result

            if not is_valid_digit(processed_image):

                st.session_state.message = (
                    "Please draw a valid digit between 0 and 9!"
                )

                st.session_state.message_type = "error"

            else:

                prediction = model.predict(input_data)

                predicted_digit = int(prediction[0])

                st.session_state.prediction = predicted_digit

                st.session_state.message = (
                    "Prediction completed successfully!"
                )

                st.session_state.message_type = "success"


# --------------------------------
# RIGHT SIDE - PREDICTION RESULT
# --------------------------------

with right_col:

    st.subheader("🤖 Prediction Result")

    if st.session_state.prediction is not None:

        st.markdown(
            f"""
            <div class="result-box">
                <div style="font-size:20px; color:#333;">
                    Predicted Digit
                </div>
                <div class="prediction">
                    {st.session_state.prediction}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.info("Your prediction will appear here.")

    st.write("")

    if st.session_state.prediction is not None:

        st.subheader("Processed Image")

        st.image(
            processed_image,
            width=180
        )


# --------------------------------
# TOP MESSAGE
# --------------------------------

if st.session_state.message:

    if st.session_state.message_type == "error":

        prediction_area.error(
            "⚠️ " + st.session_state.message
        )

    else:

        prediction_area.success(
            "🎉 " + st.session_state.message
        )


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.markdown(
    "<center>Built with Python | Streamlit | Scikit-learn | SVM</center>",
    unsafe_allow_html=True
)
