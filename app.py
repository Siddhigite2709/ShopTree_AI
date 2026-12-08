
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.tree import plot_tree


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ShopTree AI",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# LOAD MODELS + EXPERIMENT DATA
# ============================================================


# ============================================================
# LOAD MODELS + EXPERIMENT DATA
# ============================================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_models():
    model = joblib.load(BASE_DIR / "shoptree_model.pkl")
    pruned_model = joblib.load(BASE_DIR / "shoptree_pruned_model.pkl")
    return model, pruned_model


@st.cache_data
def load_experiment_data():
    depth_results = joblib.load(BASE_DIR / "shoptree_depth_results.pkl")
    importance = joblib.load(BASE_DIR / "shoptree_feature_importance.pkl")
    return depth_results, importance


model, pruned_model = load_models()
depth_results, feature_importance_df = load_experiment_data()



# ============================================================
# CONSTANTS
# ============================================================

DATASET_SIZE = 12205
INPUT_FEATURES = 17

TUNED_ACCURACY = 0.9020893076607948
TUNED_PRECISION = 0.7060518731988472
TUNED_RECALL = 0.6413612565445026
TUNED_F1 = 0.6721536351165981
TUNED_ROC_AUC = 0.9254225479252111

PRUNED_ACCURACY = 0.9008603031544449
PRUNED_PRECISION = 0.7215189873417721
PRUNED_RECALL = 0.5968586387434555
PRUNED_F1 = 0.6532951289398281
PRUNED_ROC_AUC = 0.9055856169695552

UNRESTRICTED_ACCURACY = 0.8635804997951659
UNRESTRICTED_F1 = 0.5714285714285714
UNRESTRICTED_ROC_AUC = 0.7485652314319207

BEST_DEPTH = 5
PRUNED_ALPHA = 0.00038149303146084185


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🌳 ShopTree AI")

    st.caption(
        "Advanced Decision Trees for "
        "Online Purchase Prediction"
    )

    st.divider()

    page = st.radio(
        "Navigate",
        [
            "🏠 Dashboard",
            "🔮 Purchase Predictor",
            "🌲 Tree Lab",
            "📊 Model Insights",
            "📈 Overfitting Lab",
            "🧪 Model Comparison",
            "🎓 Project Takeaways"
        ]
    )

    st.divider()

    st.markdown("### 🛍️ Project Focus")

    st.write(
        "Controlling Decision Tree complexity "
        "through tuning and pruning."
    )

    st.divider()

    st.caption("Dataset")
    st.caption("UCI Online Shoppers")

    st.caption("Model")
    st.caption("Decision Tree Classifier")


# ============================================================
# HEADER
# ============================================================

st.title("🌳 ShopTree AI")

st.subheader(
    "Advanced Decision Trees for Online Purchase Prediction"
)

st.write(
    "Predict • Control Complexity • Reduce Overfitting • Interpret"
)

st.divider()


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.header("🛍️ From Tree Construction to Tree Control")

    st.info(
        "Our project focuses on controlling Decision Tree complexity, "
        "preventing overfitting, tuning hyperparameters, pruning the "
        "tree, and interpreting the final model."
    )

    st.header("🎯 Research Question")

    st.success(
        "How can pruning and hyperparameter tuning prevent a Decision "
        "Tree from overfitting while predicting whether an online "
        "shopping session will result in a purchase?"
    )

    st.header("📦 Our Dataset")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Clean Sessions", "12,205")

    with c2:
        st.metric("Input Features", "17")

    with c3:
        st.metric("Purchase Sessions", "1,908")

    with c4:
        st.metric("No Purchase", "10,422")

    st.caption(
        "Original dataset: 12,330 sessions. "
        "125 duplicate rows were removed."
    )

    st.header("🔬 What We Did")

    steps = [
        (
            "1️⃣",
            "Preprocessing",
            "Separated numerical and categorical variables "
            "and applied one-hot encoding."
        ),
        (
            "2️⃣",
            "Baseline Tree",
            "Built an unrestricted Decision Tree to establish "
            "the overfitting problem."
        ),
        (
            "3️⃣",
            "Overfitting Experiment",
            "Compared training and testing F1 across different "
            "maximum depths."
        ),
        (
            "4️⃣",
            "Hyperparameter Tuning",
            "Used GridSearchCV with 5-fold cross-validation."
        ),
        (
            "5️⃣",
            "Cost-Complexity Pruning",
            "Used ccp_alpha to remove unnecessary branches."
        ),
        (
            "6️⃣",
            "Interpretation",
            "Analyzed feature importance and tree structure."
        )
    ]

    for icon, title, description in steps:
        with st.expander(f"{icon} {title}"):
            st.write(description)

    st.header("⚙️ How ShopTree AI Works")

    st.success(
        "Load Data → Preprocess → Train Baseline Tree → "
        "Test Different Depths → Tune Hyperparameters → "
        "Apply Cost-Complexity Pruning → Evaluate → Predict"
    )

    st.header("🏆 Best Predictive Model")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Test Accuracy", "90.21%")

    with c2:
        st.metric("Test F1", "67.22%")

    with c3:
        st.metric("ROC-AUC", "92.54%")

    st.success(
        "Hyperparameter tuning produced our strongest predictive "
        "model with max_depth = 5 and min_samples_leaf = 2."
    )


# ============================================================
# PURCHASE PREDICTOR
# ============================================================

elif page == "🔮 Purchase Predictor":

    st.header("🔮 Live Purchase Prediction")

    st.write(
        "Enter the characteristics of an online shopping session "
        "and let ShopTree AI estimate whether the session is likely "
        "to result in a purchase."
    )

    st.warning(
        "The probability is a model estimate based on patterns "
        "learned from the dataset. It should not be interpreted "
        "as a causal prediction."
    )

    st.header("📄 Session Activity")

    c1, c2, c3 = st.columns(3)

    with c1:

        administrative = st.number_input(
            "Administrative Pages",
            min_value=0,
            value=2,
            step=1
        )

        administrative_duration = st.number_input(
            "Administrative Duration",
            min_value=0.0,
            value=30.0,
            step=10.0
        )

        informational = st.number_input(
            "Informational Pages",
            min_value=0,
            value=1,
            step=1
        )

        informational_duration = st.number_input(
            "Informational Duration",
            min_value=0.0,
            value=20.0,
            step=10.0
        )

        product_related = st.number_input(
            "Product-Related Pages",
            min_value=0,
            value=20,
            step=1
        )

    with c2:

        product_related_duration = st.number_input(
            "Product-Related Duration",
            min_value=0.0,
            value=800.0,
            step=50.0
        )

        bounce_rates = st.number_input(
            "Bounce Rate",
            min_value=0.0,
            max_value=1.0,
            value=0.02,
            step=0.01,
            format="%.3f"
        )

        exit_rates = st.number_input(
            "Exit Rate",
            min_value=0.0,
            max_value=1.0,
            value=0.04,
            step=0.01,
            format="%.3f"
        )

        page_values = st.number_input(
            "Page Value",
            min_value=0.0,
            value=5.0,
            step=1.0
        )

        special_day = st.number_input(
            "Special Day",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.1
        )

    with c3:

        operating_systems = st.number_input(
            "Operating System",
            min_value=1,
            value=2,
            step=1
        )

        browser = st.number_input(
            "Browser",
            min_value=1,
            value=2,
            step=1
        )

        region = st.number_input(
            "Region",
            min_value=1,
            value=1,
            step=1
        )

        traffic_type = st.number_input(
            "Traffic Type",
            min_value=1,
            value=2,
            step=1
        )

    st.header("🌐 Session Context")

    c1, c2, c3 = st.columns(3)

    with c1:
        month = st.selectbox(
            "Month",
            [
                "Feb", "Mar", "May", "June",
                "Jul", "Aug", "Sep", "Oct",
                "Nov", "Dec"
            ]
        )

    with c2:
        visitor_type = st.selectbox(
            "Visitor Type",
            [
                "Returning_Visitor",
                "New_Visitor",
                "Other"
            ]
        )

    with c3:
        weekend = st.selectbox(
            "Weekend",
            [False, True],
            format_func=lambda x: "Yes" if x else "No"
        )

    st.divider()

    if st.button(
        "🔮 Predict Purchase",
        type="primary",
        use_container_width=True
    ):

        input_data = pd.DataFrame({
            "Administrative": [administrative],
            "Administrative_Duration": [administrative_duration],
            "Informational": [informational],
            "Informational_Duration": [informational_duration],
            "ProductRelated": [product_related],
            "ProductRelated_Duration": [product_related_duration],
            "BounceRates": [bounce_rates],
            "ExitRates": [exit_rates],
            "PageValues": [page_values],
            "SpecialDay": [special_day],
            "Month": [month],
            "OperatingSystems": [operating_systems],
            "Browser": [browser],
            "Region": [region],
            "TrafficType": [traffic_type],
            "VisitorType": [visitor_type],
            "Weekend": [weekend]
        })

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.divider()

        if prediction:
            st.success("🟢 PURCHASE LIKELY")
        else:
            st.warning("🟠 PURCHASE UNLIKELY")

        st.metric(
            "Estimated Purchase Probability",
            f"{probability:.1%}"
        )

        st.progress(float(probability))

        st.caption(
            "Prediction generated by the hyperparameter-tuned "
            "Decision Tree."
        )


# ============================================================
# TREE LAB
# ============================================================

elif page == "🌲 Tree Lab":

    st.header("🌲 Decision Tree Laboratory")

    st.write(
        "Explore how controlling tree complexity changes "
        "the structure of the Decision Tree."
    )

    tree_choice = st.radio(
        "Choose a model",
        [
            "Hyperparameter-Tuned Tree",
            "Cost-Complexity Pruned Tree"
        ],
        horizontal=True
    )

    if tree_choice == "Hyperparameter-Tuned Tree":

        selected_model = model

        st.subheader("🎯 Hyperparameter-Tuned Decision Tree")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Maximum Depth", "5")

        with c2:
            st.metric("Min Samples / Leaf", "2")

        with c3:
            st.metric("Selection Method", "5-Fold CV")

    else:

        selected_model = pruned_model

        st.subheader("✂️ Cost-Complexity Pruned Decision Tree")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("ccp_alpha", "0.000381")

        with c2:
            st.metric("Tree Depth", "8")

        with c3:
            st.metric("Leaves", "28")

    tree = selected_model.named_steps["classifier"]

    feature_names = (
        selected_model
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    st.write(
        f"**Actual tree depth:** {tree.get_depth()}   |   "
        f"**Total leaves:** {tree.get_n_leaves()}"
    )

    # IMPORTANT: interactive tree-depth control
    max_display = max(1, min(5, tree.get_depth()))

    display_depth = st.slider(
        "🌳 Visualization depth",
        min_value=1,
        max_value=max_display,
        value=min(3, max_display),
        step=1
    )

    st.caption(
        "Move the slider to explore more or fewer levels of the tree."
    )

    fig, ax = plt.subplots(figsize=(20, 9))

    plot_tree(
        tree,
        max_depth=display_depth,
        filled=True,
        feature_names=feature_names,
        class_names=[
            "No Purchase",
            "Purchase"
        ],
        fontsize=8,
        ax=ax
    )

    ax.set_title(
        f"{tree_choice} — First {display_depth} Levels"
    )

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    st.info(
        "Only the first few levels are displayed for readability. "
        "The complete tree may contain additional nodes."
    )

    with st.expander("💡 How should I explain this tree?"):

        st.write(
            "Each internal node represents a decision rule. "
            "The tree checks a feature and sends the session down "
            "one branch or another. Eventually, the session reaches "
            "a leaf containing the predicted class."
        )

        st.write(
            "Allowing the tree to grow without restrictions can "
            "create a very complex model that memorizes training data."
        )


# ============================================================
# MODEL INSIGHTS
# ============================================================

elif page == "📊 Model Insights":

    st.header("📊 What Does the Model Rely On?")

    st.write(
        "Decision Tree feature importance measures how much each "
        "feature contributes to impurity reduction across the "
        "trained tree."
    )

    st.warning(
        "Feature importance does NOT establish causation. "
        "A highly important feature is one the model relies on "
        "for prediction; it does not mean the feature causes "
        "a purchase."
    )

    clean_importance = feature_importance_df.copy()

    # Works with the actual saved column names
    feature_col = (
        "feature"
        if "feature" in clean_importance.columns
        else "Feature"
    )

    importance_col = (
        "importance"
        if "importance" in clean_importance.columns
        else "Importance"
    )

    clean_importance["Feature"] = (
        clean_importance[feature_col]
        .astype(str)
        .str.replace("num__", "", regex=False)
        .str.replace("cat__Month_", "Month: ", regex=False)
        .str.replace("cat__VisitorType_", "Visitor Type: ", regex=False)
        .str.replace("cat__Weekend_", "Weekend: ", regex=False)
    )

    clean_importance["Importance"] = clean_importance[importance_col]

    top_features = clean_importance.head(10)

    st.subheader("⭐ Top 10 Features")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        top_features["Feature"].iloc[::-1],
        top_features["Importance"].iloc[::-1]
    )

    ax.set_xlabel("Calculated Feature Importance")

    ax.set_title(
        "Top Features Used by the Tuned Decision Tree"
    )

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    display_df = top_features[
        ["Feature", "Importance"]
    ].copy()

    display_df["Importance"] = (
        display_df["Importance"] * 100
    ).round(2).astype(str) + "%"

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("🔍 Key Finding")

    st.success(
        "PageValues has a calculated feature importance of "
        "approximately 77.46%, making it the dominant feature "
        "used by this Decision Tree."
    )

    st.write(
        "This means PageValues contributes strongly to the "
        "tree's impurity reduction. It should not be interpreted "
        "as saying that PageValues causes 77% of purchases."
    )

    with st.expander("🧠 Viva explanation"):

        st.write(
            "Feature importance in a Decision Tree is based on "
            "the reduction in impurity produced by splits involving "
            "that feature. The values are normalized so that the "
            "feature importances sum to 1."
        )


# ============================================================
# OVERFITTING LAB
# ============================================================

elif page == "📈 Overfitting Lab":

    st.header("📈 Overfitting Laboratory")

    st.write(
        "We trained Decision Trees with different maximum depths "
        "and compared their training and testing F1-scores."
    )

    st.info(
        "This experiment demonstrates why simply allowing a "
        "Decision Tree to grow larger does not necessarily make "
        "it better."
    )

    depth_col = (
        "depth"
        if "depth" in depth_results.columns
        else "max_depth"
    )

    train_col = "train_f1"
    test_col = "test_f1"

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        depth_results[depth_col],
        depth_results[train_col],
        marker="o",
        label="Training F1"
    )

    ax.plot(
        depth_results[depth_col],
        depth_results[test_col],
        marker="o",
        label="Testing F1"
    )

    ax.set_xlabel("Maximum Tree Depth")
    ax.set_ylabel("F1 Score")
    ax.set_title("Decision Tree Overfitting vs Tree Depth")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    st.subheader("🔎 What Happened?")

    st.write(
        "At small depths, the tree has limited capacity and may "
        "underfit the data."
    )

    st.write(
        "As depth increases, training F1 rises because the tree "
        "becomes increasingly capable of fitting the training examples."
    )

    st.write(
        "However, after the shallow-depth region, testing F1 "
        "declines while training F1 continues to increase."
    )

    st.error(
        "That growing gap is evidence of overfitting: the tree "
        "becomes too specialized to the training data and "
        "generalizes less effectively to unseen sessions."
    )

    st.subheader("📋 Experimental Results")

    shown_results = depth_results.copy()

    shown_results.columns = [
        "Maximum Depth",
        "Training F1",
        "Testing F1"
    ]

    st.dataframe(
        shown_results.style.format({
            "Training F1": "{:.3f}",
            "Testing F1": "{:.3f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.success(
        "Key observation: the unrestricted tree reached nearly "
        "perfect training F1 but only about 57% testing F1."
    )


# ============================================================
# MODEL COMPARISON
# ============================================================

elif page == "🧪 Model Comparison":

    st.header("🧪 Model Complexity vs Performance")

    st.write(
        "We compare three versions of the Decision Tree to "
        "understand the effect of complexity control."
    )

    tuned_leaves = (
        model
        .named_steps["classifier"]
        .get_n_leaves()
    )

    comparison = pd.DataFrame({

        "Model": [
            "Unrestricted Tree",
            "Tuned Tree",
            "Pruned Tree"
        ],

        "Depth": [
            22,
            5,
            8
        ],

        "Leaves": [
            782,
            tuned_leaves,
            28
        ],

        "Test Accuracy": [
            UNRESTRICTED_ACCURACY,
            TUNED_ACCURACY,
            PRUNED_ACCURACY
        ],

        "Test F1": [
            UNRESTRICTED_F1,
            TUNED_F1,
            PRUNED_F1
        ],

        "ROC-AUC": [
            UNRESTRICTED_ROC_AUC,
            TUNED_ROC_AUC,
            PRUNED_ROC_AUC
        ]
    })

    display_comparison = comparison.copy()

    display_comparison["Test Accuracy"] = (
        display_comparison["Test Accuracy"] * 100
    ).round(2).astype(str) + "%"

    display_comparison["Test F1"] = (
        display_comparison["Test F1"] * 100
    ).round(2).astype(str) + "%"

    display_comparison["ROC-AUC"] = (
        display_comparison["ROC-AUC"] * 100
    ).round(2).astype(str) + "%"

    st.dataframe(
        display_comparison,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("📌 What Changed?")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Unrestricted Tree",
            "782 leaves"
        )

        st.write(
            "Depth 22. Training F1 reached almost 100%, "
            "but test F1 fell to 57.14%."
        )

    with c2:

        st.metric(
            "Tuned Tree",
            "Depth 5"
        )

        st.write(
            "The tuned model achieved the strongest "
            "test F1 and ROC-AUC."
        )

    with c3:

        st.metric(
            "Pruned Tree",
            "28 leaves"
        )

        st.write(
            "Pruning produced a compact and interpretable "
            "tree with strong predictive performance."
        )

    st.divider()

    st.subheader("🏆 Final Verdict")

    st.success(
        "Hyperparameter tuning produced the strongest predictive "
        "performance: 90.21% accuracy, 67.22% F1 and 92.54% ROC-AUC."
    )

    st.info(
        "Cost-complexity pruning produced a highly compact tree "
        "with only 28 leaves. Its F1 and ROC-AUC were slightly "
        "lower than the tuned model, but its simplicity improves "
        "interpretability."
    )

    st.warning(
        "The goal is not to create the largest or most complex "
        "tree. The goal is to find a model that balances learning "
        "with generalization."
    )


# ============================================================
# PROJECT TAKEAWAYS
# ============================================================

elif page == "🎓 Project Takeaways":

    st.header("🎓 Project Takeaways")

    st.subheader("✅ Advantages")

    advantages = [
        "Decision Trees are easy to interpret and visualize.",
        "They can model nonlinear relationships.",
        "They require relatively little feature scaling.",
        "Hyperparameter tuning provides systematic complexity control.",
        "Pruning can produce smaller and more interpretable trees.",
        "Feature importance provides a useful first layer of model interpretation."
    ]

    for item in advantages:
        st.write("✓", item)

    st.subheader("⚠️ Limitations")

    limitations = [
        "Decision Trees can overfit when allowed to grow too deeply.",
        "Feature importance can be biased toward certain variables.",
        "The model is sensitive to changes in the training data.",
        "A single Decision Tree may be less robust than ensemble methods.",
        "Class imbalance means accuracy alone is not sufficient for evaluation."
    ]

    for item in limitations:
        st.write("•", item)

    st.subheader("🚀 Advanced Developments")

    with st.expander("🌲 Random Forest"):
        st.write(
            "Combines many Decision Trees and aggregates their "
            "predictions to improve robustness and reduce variance."
        )

    with st.expander("⚡ Gradient Boosting"):
        st.write(
            "Builds trees sequentially, with later trees focusing "
            "on errors made by earlier trees."
        )

    with st.expander("🚀 XGBoost / LightGBM"):
        st.write(
            "Modern gradient-boosting frameworks designed for "
            "high predictive performance and efficient training."
        )

    with st.expander("🔍 Explainable AI"):
        st.write(
            "Techniques such as SHAP can provide more detailed "
            "explanations of how individual features influence "
            "specific predictions."
        )

    st.subheader("💡 Final Conclusion")

    st.success(
        "The best Decision Tree is not the largest tree — "
        "it is the tree that balances learning with generalization."
    )

    st.write(
        "Our unrestricted tree demonstrated severe overfitting. "
        "Hyperparameter tuning improved performance on unseen data, "
        "while cost-complexity pruning produced an especially "
        "compact model."
    )

    st.divider()

    st.header("🎤 Quick Viva Points")

    with st.expander("Why did we use F1 instead of only accuracy?"):
        st.write(
            "The dataset is imbalanced: most sessions do not result "
            "in a purchase. F1 balances precision and recall, making "
            "it more informative for the positive purchase class."
        )

    with st.expander("What is hyperparameter tuning?"):
        st.write(
            "It is the systematic search for model settings such as "
            "maximum depth, minimum samples per split and minimum "
            "samples per leaf. We used GridSearchCV with 5-fold "
            "cross-validation."
        )

    with st.expander("What is pruning?"):
        st.write(
            "Pruning removes branches that add complexity without "
            "sufficient predictive value. Our implementation used "
            "cost-complexity pruning through ccp_alpha."
        )

    with st.expander("Why is the unrestricted tree overfitting?"):
        st.write(
            "It grew to depth 22 with 782 leaves and achieved almost "
            "perfect training performance, while test F1 remained "
            "much lower. This indicates poor generalization."
        )

    with st.expander("What is our main result?"):
        st.write(
            "The hyperparameter-tuned tree achieved 90.21% test "
            "accuracy, 67.22% test F1 and 92.54% ROC-AUC, while "
            "using a maximum depth of 5."
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🌳 ShopTree AI • Advanced Decision Trees • "
    "UCI Online Shoppers Purchasing Intention Dataset"
)

st.caption(
    "Project focus: Overfitting • Hyperparameters • "
    "Pruning • Feature Importance • Model Interpretation"
)
