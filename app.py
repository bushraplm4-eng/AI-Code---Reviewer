import streamlit as st
import ast
import pandas as pd
import numpy as np
from radon.complexity import cc_visit
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# Train Lightweight ML Model
# -------------------------------

@st.cache_resource
def train_model():
    np.random.seed(42)

    data = pd.DataFrame({
        "lines": np.random.randint(20, 500, 200),
        "functions": np.random.randint(1, 25, 200),
        "complexity": np.random.randint(1, 60, 200)
    })

    data["bug_risk"] = (
        (data["lines"] > 300) |
        (data["complexity"] > 30)
    ).astype(int)

    X = data[["lines", "functions", "complexity"]]
    y = data["bug_risk"]

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)

    return model

model = train_model()

# -------------------------------
# Code Feature Extraction
# -------------------------------

def analyze_code(code):
    lines = len(code.split("\n"))

    try:
        tree = ast.parse(code)
        functions = len([
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        ])
    except:
        functions = 0

    complexity_blocks = cc_visit(code)
    complexity = sum(block.complexity for block in complexity_blocks)

    return lines, functions, complexity

# -------------------------------
# Streamlit UI
# -------------------------------

st.set_page_config(page_title="AI Code Reviewer", layout="centered")

st.title("💻 AI Code Reviewer & Bug Risk Predictor")
st.markdown("Analyze your Python code complexity and predict bug probability using AI.")

code_input = st.text_area("Paste Python Code Below:", height=300)

if st.button("🔍 Analyze Code"):

    if code_input.strip() == "":
        st.warning("⚠ Please paste some Python code first.")
    else:
        lines, functions, complexity = analyze_code(code_input)

        input_data = pd.DataFrame(
            [[lines, functions, complexity]],
            columns=["lines", "functions", "complexity"]
        )

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1] * 100

        st.subheader("📊 Code Metrics")
        st.write(f"• Total Lines: {lines}")
        st.write(f"• Functions: {functions}")
        st.write(f"• Cyclomatic Complexity: {complexity}")

        st.subheader("🤖 Bug Risk Prediction")

        if prediction == 1:
            st.error(f"⚠ High Bug Risk ({probability:.2f}%)")
        else:
            st.success(f"✅ Low Bug Risk ({probability:.2f}%)")

        st.subheader("💡 Suggestions")

        if complexity > 25:
            st.write("• Reduce nested loops and conditions.")
        if lines > 300:
            st.write("• Split large file into smaller modules.")
        if functions < 2:
            st.write("• Improve modularization using more functions.")
        if complexity <= 25 and lines <= 300:
            st.write("• Code structure looks manageable.")

        st.subheader("📈 Final Risk Score")
        st.progress(int(probability))