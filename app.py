import streamlit as st
from PIL import Image
import pandas as pd
import os
import cv2

from src.inference import FishVisionPipeline

# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------

st.set_page_config(
    page_title="FishVisionAI",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------
# Custom CSS
# ---------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

.block-container{
    padding-top:2rem;
}

.title{
    font-size:42px;
    font-weight:bold;
    color:#1565C0;
}

.subtitle{
    font-size:18px;
    color:#616161;
}

.metric-box{
    background:#ffffff;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 2px 12px rgba(0,0,0,0.1);
    text-align:center;
}

table{
    width:100%;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# Sidebar
# ---------------------------------------------------

st.sidebar.title("🐟 FishVisionAI")

st.sidebar.markdown("---")

st.sidebar.write("### AI Modules")

st.sidebar.success("✅ Fish Detection")

st.sidebar.success("✅ Species Classification")

st.sidebar.success("✅ Disease Classification")

st.sidebar.success("✅ Biomass Estimation")

st.sidebar.markdown("---")

st.sidebar.write("Developed using")

st.sidebar.write("• YOLOv8")

st.sidebar.write("• EfficientNet-B3")

st.sidebar.write("• EfficientNet-B0")

st.sidebar.write("• Streamlit")

st.sidebar.markdown("---")

st.sidebar.info("AQUACULTURE")

# ---------------------------------------------------
# Title
# ---------------------------------------------------

st.markdown(
    "<div class='title'>🐟 FishVisionAI</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>AI-powered Fish Detection, Species Classification, Disease Diagnosis and Biomass Estimation</div>",
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------------------------------------------
# Load Pipeline
# ---------------------------------------------------

@st.cache_resource
def load_pipeline():

    return FishVisionPipeline()

pipeline = load_pipeline()

# ---------------------------------------------------
# Upload Image
# ---------------------------------------------------

uploaded_file = st.file_uploader(
    "📤 Upload Fish Image",
    type=["jpg","jpeg","png"]
)
# ---------------------------------------------------
# Process Image
# ---------------------------------------------------

if uploaded_file is not None:

    # Create uploads folder if it doesn't exist
    os.makedirs("uploads", exist_ok=True)

    image_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    # Save uploaded image
    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("✅ Image uploaded successfully!")

    st.markdown("---")

    col1, col2 = st.columns(2)

    # ------------------------------
    # Original Image
    # ------------------------------

    with col1:

        st.subheader("📷 Uploaded Image")

        image = Image.open(image_path)

        st.image(
            image,
            use_container_width=True
        )

    # ------------------------------
# Run Pipeline
# ------------------------------

    with st.spinner("🔍 Running FishVisionAI..."):

        try:
            results = pipeline.run(image_path)

        except Exception as e:
            st.error(f"❌ {e}")
            st.stop()

# ------------------------------
# No Fish Detected
# ------------------------------

    if len(results) == 0:

        st.error("""
    ### ❌ No Fish Detected

    Possible reasons:

    • The fish is not part of the YOLO detection dataset.

    • The image angle/background is very different.

    • The fish is too small.

    • Detection confidence is below the threshold.

    Try another supported image.
    """)

        st.stop()

# ------------------------------
# Detection Result
# ------------------------------

    with col2:

        st.subheader("🎯 Detection Result")

        annotated_path = "outputs/detected_image.jpg"

        if os.path.exists(annotated_path):

            annotated = cv2.imread(annotated_path)

            annotated = cv2.cvtColor(
                annotated,
                cv2.COLOR_BGR2RGB
            )

            st.image(
                annotated,
                use_container_width=True
            )

        else:

            st.warning("Annotated image not found.")

    st.markdown("---")

# ---------------------------------------------------
# Metrics
# ---------------------------------------------------

    fish_count = len(results)

    avg_species = sum(
        fish["species_confidence"]
        for fish in results
    ) / fish_count

    avg_disease = sum(
        fish["disease_confidence"]
        for fish in results
    ) / fish_count

    avg_detection = sum(
        fish["detection_confidence"]
        for fish in results
    ) / fish_count

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "🐟 Fish Detected",
        fish_count
    )

    m2.metric(
        "🎯 Detection",
        f"{avg_detection:.2f}%"
    )

    m3.metric(
        "🧬 Species",
        f"{avg_species:.2f}%"
    )

    m4.metric(
        "🦠 Disease",
        f"{avg_disease:.2f}%"
    )

    st.markdown("---")
# ---------------------------------------------------
# Results Table
# ---------------------------------------------------

    st.subheader("📋 Detection Results")

    table = []

    for fish in results:

        table.append({

            "Fish ID": fish["id"],

            "Species": fish["species"],

            "Species Confidence (%)": fish["species_confidence"],

            "Disease": fish["disease"],

            "Disease Confidence (%)": fish["disease_confidence"],

            "Length (cm)": fish["length_cm"],

            "Weight (g)": fish["weight_g"],

            "Detection (%)": fish["detection_confidence"]

        })

    df = pd.DataFrame(table)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )
    st.markdown("---")

    st.subheader("🐟 Fish Details")

    for fish in results:

        with st.expander(f"Fish #{fish['id']}"):

            c1, c2 = st.columns([1,2])

            with c1:

                st.image(
                    fish["crop_path"],
                    caption=f"Fish #{fish['id']}",
                    use_container_width=True
                )

            with c2:

                st.write(f"### 🐟 Species")
                st.success(fish["species"])

                st.progress(fish["species_confidence"]/100)

                st.write(f"{fish['species_confidence']} %")

                st.write("")

                st.write("### 🦠 Disease")
                st.warning(fish["disease"])

                st.progress(fish["disease_confidence"]/100)

                st.write(f"{fish['disease_confidence']} %")

                st.write("")

                st.write(f"📏 Length : **{fish['length_cm']} cm**")

                st.write(f"⚖️ Weight : **{fish['weight_g']} g**")

                st.write(f"🎯 Detection : **{fish['detection_confidence']} %**")

                st.markdown("---")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(

        "⬇ Download Results CSV",

        csv,

        "fish_results.csv",

        "text/csv"

    )

    if os.path.exists("outputs/detected_image.jpg"):

        with open("outputs/detected_image.jpg","rb") as file:

            st.download_button(

                "🖼 Download Detection Image",

                file,

                file_name="fish_detection.jpg",

                mime="image/jpeg"

            )

