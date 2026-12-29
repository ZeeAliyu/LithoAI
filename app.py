
import streamlit as st
import lasio
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import io
from groq import Groq

# Page configuration
st.set_page_config(
    page_title="LithoAI",
    page_icon="🪨",
    layout="wide"
)

# Refined light design: warm ivory, forest green and muted gold
st.markdown("""
<style>
/* Main application background and default text */
.stApp {
    background: #F5F3EE;
    color: #26332F;
}

/* Keep the page spacious without stretching content excessively */
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1220px;
}

/* Headings */
h1, h2, h3 {
    color: #193B36 !important;
    font-weight: 700 !important;
    letter-spacing: -0.45px;
}

/* General text */
p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
    color: #52615B;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #EAEDE7;
    border-right: 1px solid #D8DED6;
}

/* Upload area: centred and deliberately narrower */
[data-testid="stFileUploader"] {
    max-width: 760px;
    margin: 0 auto;
    background: #FFFFFF;
    border: 1px dashed #9AAFA3;
    border-radius: 16px;
    padding: 14px 16px;
    box-shadow: 0 5px 18px rgba(25, 59, 54, 0.05);
}

/* Upload dropzone */
[data-testid="stFileUploader"] section {
    background: #FBFCFA;
    border-radius: 11px;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: #193B36;
    color: #FFFFFF;
    border: 1px solid #193B36;
    border-radius: 9px;
    padding: 0.58rem 1.1rem;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #28574D;
    color: #FFFFFF;
    border-color: #28574D;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #DCE2DC;
    border-radius: 12px;
    overflow: hidden;
    background: #FFFFFF;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E0E5DF;
    padding: 17px;
    border-radius: 13px;
    box-shadow: 0 3px 12px rgba(25, 59, 54, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #65736C;
}

[data-testid="stMetricValue"] {
    color: #193B36;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 11px;
}

/* Dividers */
hr {
    border-color: #DCE2DC;
}

/* Expanders */
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #DCE2DC;
    border-radius: 11px;
}

/* Chat input and messages */
[data-testid="stChatMessage"] {
    border-radius: 12px;
}

/* Make the upload heading and content feel like a focused section */
.upload-intro {
    max-width: 760px;
    margin: 0 auto 0.6rem auto;
}
</style>
""", unsafe_allow_html=True)

# Application title and introduction
st.title("LithoAI")
st.subheader("AI-Powered Lithology Identification from Well Logs")

st.markdown(
    """
    Upload a LAS well-log file to identify lithology and explore
    predicted rock formations at different depths.
    """
)

st.divider()

# Load trained model and configuration
from huggingface_hub import hf_hub_download

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="ZeeAliyu/Lithoai-model",
        filename="lithoai_random_forest.pkl"
    )

    model = joblib.load(model_path)

    with open("lithoai_config.pkl", "rb") as f:
        config = joblib.load(f)

    return model, config

model, config = load_model()

try:
    model, config = load_model()
    feature_columns = config["features"]
    lithology_names = config["lithology_names"]
    st.success("Lithology prediction model loaded successfully!")
except FileNotFoundError:
    st.error(
        "Model files not found. Please ensure "
        "lithoai_random_forest.pkl and lithoai_config.pkl "
        "are in the application folder."
    )
    st.stop()

# LAS file upload
st.header("Upload Well Log Data")
st.caption("Select a .las file from your computer. The upload area is centred for easier access.")

uploaded_file = st.file_uploader(
    "Choose a LAS file",
    type=["las"],
    help="Upload a well-log file in LAS format."
)

if uploaded_file is not None:
    try:
        las_content = uploaded_file.getvalue().decode("utf-8", errors="replace")
        las = lasio.read(io.StringIO(las_content))

        # Convert LAS data into a DataFrame
        well_data = las.df().reset_index()

        # Standardise curve names
        well_data.columns = [
            str(column).strip().upper()
            for column in well_data.columns
        ]

        st.success("LAS file uploaded successfully!")

        st.write("### Well Log Data Preview")
        st.dataframe(well_data.head(10), use_container_width=True)
        st.write(f"**Total depth measurements:** {len(well_data):,}")

        # Check required curves
        required_curves = ["DEPT"] + feature_columns
        missing_curves = [
            curve for curve in required_curves
            if curve not in well_data.columns
        ]

        if missing_curves:
            st.error(
                "This LAS file is missing required curves: "
                + ", ".join(missing_curves)
            )
        else:
            st.success("All required curves are available.")

            # Convert required measurements to numeric values
            for curve in required_curves:
                well_data[curve] = pd.to_numeric(
                    well_data[curve], errors="coerce"
                )

            # Replace LAS NULL values
            well_data[required_curves] = (
                well_data[required_curves].replace(-999.25, np.nan)
            )

            # Identify rows with complete measurements
            valid_rows = (
                np.isfinite(well_data[feature_columns]).all(axis=1)
                & np.isfinite(well_data["DEPT"])
            )

            if valid_rows.sum() == 0:
                st.warning(
                    "No valid depth measurements with all four "
                    "required curves were found."
                )
            else:
                # Predict lithology
                predictions = model.predict(
                    well_data.loc[valid_rows, feature_columns]
                )

                # Convert lithology codes to names
                well_data["Predicted Lithology"] = "Not predicted"
                well_data.loc[valid_rows, "Predicted Lithology"] = [
                    lithology_names.get(int(code), "Unknown")
                    for code in predictions
                ]

                # Prediction Summary Dashboard
                st.header("Lithology Prediction Dashboard")
                predicted_data = well_data.loc[valid_rows].copy()

                total_measurements = len(well_data)
                successful_predictions = len(predicted_data)
                skipped_measurements = total_measurements - successful_predictions
                lithology_count = predicted_data["Predicted Lithology"].nunique()

                # Summary metrics
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Measurements", f"{total_measurements:,}")
                col2.metric("Successful Predictions", f"{successful_predictions:,}")
                col3.metric("Skipped Measurements", f"{skipped_measurements:,}")
                col4.metric("Lithologies Identified", lithology_count)

                st.divider()

                # Lithology distribution
                st.subheader("Lithology Distribution")
                lithology_counts = predicted_data["Predicted Lithology"].value_counts()

                distribution = pd.DataFrame({
                    "Lithology": lithology_counts.index,
                    "Samples": lithology_counts.values
                })
                distribution["Percentage"] = (
                    distribution["Samples"] / distribution["Samples"].sum() * 100
                )

                col_chart, col_table = st.columns([1.5, 1])

                with col_chart:
                    fig, ax = plt.subplots(figsize=(9, 5))
                    bars = ax.barh(
                        distribution["Lithology"],
                        distribution["Percentage"],
                        color="#B68A4E"
                    )
                    ax.set_xlabel("Percentage of Predictions")
                    ax.set_title("Predicted Lithology Distribution")
                    ax.invert_yaxis()
                    ax.set_facecolor("#FFFFFF")
                    fig.patch.set_facecolor("#FFFFFF")
                    ax.tick_params(colors="#52615B")
                    ax.xaxis.label.set_color("#52615B")
                    ax.title.set_color("#193B36")

                    for spine in ax.spines.values():
                        spine.set_color("#DCE2DC")

                    for bar, percentage in zip(bars, distribution["Percentage"]):
                        ax.text(
                            bar.get_width() + 0.3,
                            bar.get_y() + bar.get_height() / 2,
                            f"{percentage:.1f}%",
                            va="center",
                            color="#193B36"
                        )
                    st.pyplot(fig)
                    plt.close(fig)

                with col_table:
                    st.write("**Prediction breakdown**")
                    st.dataframe(
                        distribution.style.format({
                            "Samples": "{:,.0f}",
                            "Percentage": "{:.2f}%"
                        }),
                        use_container_width=True,
                        hide_index=True
                    )

                # Download Prediction Results
                st.divider()
                st.subheader("Download Results")
                csv_data = well_data.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Predictions as CSV",
                    data=csv_data,
                    file_name="lithoai_predictions.csv",
                    mime="text/csv"
                )

                # Well Log Visualisation
                st.divider()
                st.header("Well Log Visualisation")

                plot_data = well_data.loc[valid_rows].copy()
                plot_data = plot_data.sort_values("DEPT")
                depths = plot_data["DEPT"].to_numpy()

                fig, axes = plt.subplots(
                    ncols=5,
                    figsize=(18, 12),
                    sharey=True,
                    gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.7]}
                )

                curves = ["GR", "RDEP", "DTC", "RHOB"]
                curve_titles = [
                    "Gamma Ray",
                    "Deep Resistivity",
                    "Sonic",
                    "Bulk Density"
                ]

                for ax, curve, title in zip(axes[:4], curves, curve_titles):
                    ax.plot(plot_data[curve], depths, linewidth=0.7)
                    ax.set_title(title)
                    ax.set_xlabel(curve)
                    ax.grid(True, alpha=0.3)

                if len(depths) > 1:
                    depth_edges = np.empty(len(depths) + 1)
                    depth_edges[1:-1] = (depths[:-1] + depths[1:]) / 2
                    depth_edges[0] = depths[0] - (depths[1] - depths[0]) / 2
                    depth_edges[-1] = depths[-1] + (depths[-1] - depths[-2]) / 2

                    lithology_to_code = {
                        name: code for code, name in lithology_names.items()
                    }

                    predicted_codes = (
                        plot_data["Predicted Lithology"]
                        .map(lithology_to_code)
                        .to_numpy()
                    )

                    lithology_codes = sorted(lithology_names.keys())

                    lithology_colours = plt.cm.tab20(
                        np.linspace(0, 1, len(lithology_codes))
                    )

                    colour_map = dict(zip(lithology_codes, lithology_colours))

                    # Create lithology colour legend
                    legend_handles = [
                        Patch(
                            facecolor=colour_map[code],
                            label=lithology_names[code]
                        )
                        for code in lithology_codes
                    ]

                    for i, code in enumerate(predicted_codes):
                        axes[4].axhspan(
                            depth_edges[i],
                            depth_edges[i + 1],
                            color=colour_map[code],
                            linewidth=0
                        )

                axes[4].set_title("Predicted Lithology")
                axes[4].set_xticks([])
                axes[4].set_xlabel("Rock Type")

                axes[0].set_ylabel("Depth (m)")
                axes[0].invert_yaxis()

                fig.suptitle(
                    "Well Log Curves and Predicted Lithology",
                    fontsize=14
                )

                # Display lithology colour legend
                fig.legend(
                    handles=legend_handles,
                    loc="lower center",
                    ncol=4,
                    bbox_to_anchor=(0.5, -0.02),
                    frameon=True,
                    facecolor="white",
                    edgecolor="#CCCCCC",
                    fontsize=9,
                    labelcolor="#222222"
                )
                plt.tight_layout(rect=[0, 0.10, 1, 1])

                st.pyplot(fig)
                plt.close(fig)
                    
                plt.close(fig)

                # Groq Assistant
                st.divider()
                st.header("LithoAI Interpretation Assistant")
                st.write(
                    "Ask questions about your well-log results "
                    "and receive AI-assisted geological explanations."
                )

                try:
                    groq_api_key = st.secrets["GROQ_API_KEY"]
                except Exception:
                    groq_api_key = None

                if not groq_api_key:
                    st.info(
                        "The AI assistant is not connected yet. "
                        "Add your GROQ_API_KEY to Streamlit Secrets to activate it."
                    )
                else:
                    depth_min = predicted_data["DEPT"].min()
                    depth_max = predicted_data["DEPT"].max()
                    curve_summary = (
                        predicted_data[feature_columns]
                        .describe()
                        .loc[["mean", "min", "max"]]
                        .round(3)
                        .to_string()
                    )

                    well_context = f"""
                    APPLICATION: LithoAI
                    TASK: Assist with interpreting the uploaded well-log data.
                    PREDICTION SUMMARY:
                    Total measurements: {total_measurements}
                    Successful predictions: {successful_predictions}
                    Skipped measurements: {skipped_measurements}
                    Number of predicted lithologies: {lithology_count}
                    DEPTH INFORMATION:
                    Minimum depth: {depth_min}
                    Maximum depth: {depth_max}
                    PREDICTED LITHOLOGY DISTRIBUTION:
                    {distribution.to_string(index=False)}
                    WELL-LOG CURVE STATISTICS:
                    {curve_summary}
                    MODEL INFORMATION:
                    Predictions were generated using a Random Forest classifier.
                    """

                    if ("lithoai_chat_file" not in st.session_state or 
                            st.session_state.lithoai_chat_file != uploaded_file.name):
                        st.session_state.lithoai_chat_file = uploaded_file.name
                        st.session_state.lithoai_chat_history = []

                    for message in st.session_state.lithoai_chat_history:
                        with st.chat_message(message["role"]):
                            st.markdown(message["content"])

                    user_question = st.chat_input("Ask a question about your well-log results...")

                    if user_question:
                        with st.chat_message("user"):
                            st.markdown(user_question)

                        try:
                            groq_client = Groq(api_key=groq_api_key)
                            messages = [
                                {
                                    "role": "system",
                                    "content": "You are LithoAI's geological interpretation assistant. Answer clearly using the supplied well data."
                                },
                                {
                                    "role": "system",
                                    "content": well_context
                                }
                            ]
                            messages.extend(st.session_state.lithoai_chat_history)
                            messages.append({
                                "role": "user",
                                "content": user_question
                            })

                            response = groq_client.chat.completions.create(
                                model="openai/gpt-oss-120b",
                                messages=messages,
                                temperature=0.3
                            )
                            assistant_reply = response.choices[0].message.content

                            with st.chat_message("assistant"):
                                st.markdown(assistant_reply)

                            st.session_state.lithoai_chat_history.extend([
                                {"role": "user", "content": user_question},
                                {"role": "assistant", "content": assistant_reply}
                            ])
                        except Exception as e:
                            st.error(f"Unable to generate a response: {e}")

    except Exception as e:
        st.error(f"Unable to read or process the LAS file: {e}")
