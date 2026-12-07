
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PromptLab | Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# 2. CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1 {
        font-weight: 750;
    }

    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        padding: 18px;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.15);
    }

    .subtitle {
        color: #8993A4;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. LOAD EXPERIMENT DATA
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

@st.cache_data
def load_data():

    experiment = pd.read_csv(
        RESULTS_DIR / "experiment_results.csv"
    )

    quality = pd.read_csv(
        RESULTS_DIR / "quality_evaluation_suggestions.csv"
    )

    experiment = experiment[
        experiment["status"] == "SUCCESS"
    ].copy()

    quality = quality.dropna(
        subset=["question_id", "strategy"]
    ).copy()

    return experiment, quality


try:
    experiment_df, quality_df = load_data()

except Exception as e:
    st.error(f"Unable to load project data: {e}")
    st.stop()


# --------------------------------------------------
# 4. PREPARE ANALYTICS
# --------------------------------------------------

quality_metrics = [
    "correctness",
    "relevance",
    "clarity",
    "completeness",
    "instruction_adherence"
]

strategies = [
    "BASIC PROMPTING",
    "ROLE-BASED PROMPTING",
    "FEW-SHOT PROMPTING"
]

# Convert score columns to numeric
for column in quality_metrics:
    quality_df[column] = pd.to_numeric(
        quality_df[column], errors="coerce"
    )

quality_df["average_score"] = pd.to_numeric(
    quality_df["average_score"], errors="coerce"
)

experiment_df["response_time_seconds"] = pd.to_numeric(
    experiment_df["response_time_seconds"],
    errors="coerce"
)

experiment_df["word_count"] = pd.to_numeric(
    experiment_df["word_count"],
    errors="coerce"
)

# Strategy-wise quality summary
quality_summary = (
    quality_df.groupby("strategy")[quality_metrics + ["average_score"]]
    .mean()
    .reindex(strategies)
)

# Strategy-wise performance summary
performance_summary = (
    experiment_df.groupby("prompting_strategy")
    .agg(
        average_response_time=("response_time_seconds", "mean"),
        average_word_count=("word_count", "mean"),
        successful_responses=("status", "count")
    )
    .reindex(strategies)
)

# Combined summary
final_summary = quality_summary.join(performance_summary)


# --------------------------------------------------
# 5. SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.title("🧠 PromptLab")

    st.caption("Prompt Engineering Analytics")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Strategy Comparison",
            "Response Explorer",
            "Quality Evaluation",
            "Methodology"
        ]
    )

    st.divider()

    st.caption("PROJECT INFORMATION")

    st.write("**Model:** Gemini 3.5 Flash Lite")
    st.write("**Dataset:** 15 Questions")
    st.write("**Strategies:** 3")
    st.write("**Evaluations:** LLM-assisted")

    st.divider()

    st.caption("PromptLab | Academic Project")


# --------------------------------------------------
# 6. OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    st.title("Prompt Engineering Analytics")

    st.markdown(
        '<p class="subtitle">Explore how different prompting '
        'strategies influence LLM response quality and efficiency.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    total_responses = len(experiment_df)
    total_questions = experiment_df["question_id"].nunique()
    total_strategies = experiment_df["prompting_strategy"].nunique()
    total_evaluations = len(quality_df)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Generated Responses", total_responses)
    col2.metric("Questions Tested", total_questions)
    col3.metric("Prompting Strategies", total_strategies)
    col4.metric("Evaluations", total_evaluations)

    st.divider()

    st.subheader("Overall Strategy Performance")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            final_summary.reset_index(),
            x="strategy",
            y="average_score",
            color="strategy",
            title="Average Response Quality",
            labels={
                "strategy": "Prompting Strategy",
                "average_score": "Average Score"
            },
            range_y=[0, 5]
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            final_summary.reset_index(),
            x="strategy",
            y="average_response_time",
            color="strategy",
            title="Average Response Time",
            labels={
                "strategy": "Prompting Strategy",
                "average_response_time": "Time (seconds)"
            }
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Strategy Summary")

    st.dataframe(
        final_summary.round(2),
        use_container_width=True
    )


# --------------------------------------------------
# 7. STRATEGY COMPARISON PAGE
# --------------------------------------------------

elif page == "Strategy Comparison":

    st.title("Strategy Comparison")

    st.caption(
        "Compare response quality, generation time and output length."
    )

    st.subheader("Quality Across Evaluation Criteria")

    quality_plot = quality_summary[quality_metrics].reset_index()

    quality_plot = quality_plot.melt(
        id_vars="strategy",
        var_name="Evaluation Criterion",
        value_name="Average Score"
    )

    fig = px.bar(
        quality_plot,
        x="Evaluation Criterion",
        y="Average Score",
        color="strategy",
        barmode="group",
        range_y=[0, 5],
        title="Quality Metric Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            final_summary.reset_index(),
            x="strategy",
            y="average_word_count",
            color="strategy",
            title="Average Response Length",
            labels={
                "strategy": "Strategy",
                "average_word_count": "Word Count"
            }
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            final_summary.reset_index(),
            x="strategy",
            y="average_response_time",
            color="strategy",
            title="Average Generation Time",
            labels={
                "strategy": "Strategy",
                "average_response_time": "Seconds"
            }
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detailed Comparison")

    st.dataframe(
        final_summary.round(2),
        use_container_width=True
    )


# --------------------------------------------------
# 8. RESPONSE EXPLORER PAGE
# --------------------------------------------------

elif page == "Response Explorer":

    st.title("Response Explorer")

    st.caption(
        "Inspect and compare actual responses generated by each strategy."
    )

    question_ids = sorted(
        experiment_df["question_id"].unique()
    )

    selected_question = st.selectbox(
        "Select a question",
        question_ids
    )

    selected_data = experiment_df[
        experiment_df["question_id"] == selected_question
    ]

    question_text = selected_data.iloc[0]["question"]

    st.info(f"**Question:** {question_text}")

    st.divider()

    columns = st.columns(3)

    for index, strategy in enumerate(strategies):

        response_data = selected_data[
            selected_data["prompting_strategy"] == strategy
        ]

        with columns[index]:

            st.subheader(strategy.replace(" PROMPTING", ""))

            if response_data.empty:

                st.warning("No response available.")
                continue

            response = response_data.iloc[0]

            st.metric(
                "Response Time",
                f"{response['response_time_seconds']:.2f} sec"
            )

            st.metric(
                "Word Count",
                int(response["word_count"])
            )

            with st.expander("Read Full Response", expanded=True):

                st.write(response["response"])

            evaluation = quality_df[
                (quality_df["question_id"] == selected_question)
                & (quality_df["strategy"] == strategy)
            ]

            if not evaluation.empty:

                score = evaluation.iloc[0]["average_score"]

                st.metric(
                    "Quality Score",
                    f"{score:.2f} / 5"
                )


# --------------------------------------------------
# 9. QUALITY EVALUATION PAGE
# --------------------------------------------------

elif page == "Quality Evaluation":

    st.title("Quality Evaluation")

    st.caption(
        "Explore LLM-assisted evaluation scores and justifications."
    )

    selected_strategy = st.selectbox(
        "Filter by strategy",
        ["All Strategies"] + strategies
    )

    filtered_quality = quality_df.copy()

    if selected_strategy != "All Strategies":

        filtered_quality = filtered_quality[
            filtered_quality["strategy"] == selected_strategy
        ]

    st.subheader("Evaluation Score Comparison")

    fig = px.bar(
        quality_summary.reset_index().melt(
            id_vars="strategy",
            value_vars=quality_metrics,
            var_name="Criterion",
            value_name="Score"
        ),
        x="Criterion",
        y="Score",
        color="strategy",
        barmode="group",
        range_y=[0, 5]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Individual Evaluation Records")

    display_columns = [
        "question_id",
        "strategy",
        "correctness",
        "relevance",
        "clarity",
        "completeness",
        "instruction_adherence",
        "average_score",
        "justification"
    ]

    st.dataframe(
        filtered_quality[display_columns],
        use_container_width=True,
        hide_index=True
    )

    csv_data = filtered_quality.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Evaluation Records",
        data=csv_data,
        file_name="promptlab_quality_evaluations.csv",
        mime="text/csv"
    )

    st.warning(
        "Scores are LLM-assisted evaluation suggestions. "
        "They should be interpreted with human-review and "
        "self-evaluation limitations in mind."
    )


# --------------------------------------------------
# 10. METHODOLOGY PAGE
# --------------------------------------------------

elif page == "Methodology":

    st.title("Experimental Methodology")

    st.caption(
        "Understand the experimental setup behind PromptLab."
    )

    st.subheader("Experiment Configuration")

    st.write("""
    PromptLab investigates the effect of different prompt
    engineering strategies on the quality and efficiency
    of responses generated by a Large Language Model.
    """)

    st.subheader("Prompting Strategies")

    with st.expander("1. Basic Prompting"):

        st.write("""
        The original question is submitted directly to the model
        without additional role-based instructions or examples.
        """)

    with st.expander("2. Role-Based Prompting"):

        st.write("""
        The model is assigned the role of an experienced
        Computer Science professor and instructed to explain
        concepts to beginners using simple language and examples.
        """)

    with st.expander("3. Few-Shot Prompting"):

        st.write("""
        The model receives example question-answer pairs and
        follows a structured Definition, Explanation and Example
        format.
        """)

    st.subheader("Evaluation Criteria")

    st.write("""
    Each generated response is evaluated using five criteria:

    - Correctness
    - Relevance
    - Clarity
    - Completeness
    - Instruction Adherence

    Each criterion is assigned a score from 1 to 5.
    """)

    st.subheader("Performance Metrics")

    st.write("""
    The experiment also measures:

    - Average response generation time
    - Average response word count
    - Successful response count
    - Overall average quality score
    """)

    st.subheader("Evaluation Limitation")

    st.warning("""
    The same Gemini model family is used for generation
    and LLM-assisted evaluation. This can introduce evaluator
    bias. The scores are therefore treated as evaluation
    suggestions rather than objective ground truth.
    """)
