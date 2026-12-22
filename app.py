

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import os

# Load trained ML model
model = joblib.load("models/house_price_model.pkl")


def predict_price(area, bedrooms, bathrooms, age, history):
    if area is None or area <= 0:
        return "Enter a valid area.", history, history

    if bedrooms is None or bedrooms <= 0:
        return "Enter valid bedrooms.", history, history

    if bathrooms is None or bathrooms <= 0:
        return "Enter valid bathrooms.", history, history

    if age is None or age < 0:
        return "Enter a valid property age.", history, history

    features = np.array([[area, bedrooms, bathrooms, age]])
    prediction = model.predict(features)[0]

    if prediction <= 0:
        return "Unable to estimate a valid price.", history, history

    result = f"₹ {prediction:,.2f}"

    new_entry = (
        f"Area: {area} sq.ft. | Bedrooms: {bedrooms} | "
        f"Bathrooms: {bathrooms} | Age: {age} years | Price: {result}"
    )

    history = (history or "") + new_entry + "\n"

    return result, history, history


def export_history(history):
    if not history:
        return None

    os.makedirs("exports", exist_ok=True)

    rows = []
    for entry in history.strip().split("\n"):
        parts = entry.split(" | ")
        if len(parts) == 5:
            rows.append({
                "Area": parts[0].replace("Area: ", "").replace(" sq.ft.", ""),
                "Bedrooms": parts[1].replace("Bedrooms: ", ""),
                "Bathrooms": parts[2].replace("Bathrooms: ", ""),
                "Age": parts[3].replace("Age: ", "").replace(" years", ""),
                "Predicted Price": parts[4].replace("Price: ₹ ", "").replace(",", "")
            })

    if not rows:
        return None

    file_path = os.path.abspath("exports/prediction_history.csv")
    pd.DataFrame(rows).to_csv(file_path, index=False)

    return file_path


def clear_history():
    return "", "", "", None


with gr.Blocks(
    title="House Price Prediction",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown("""
    # 🏡 House Price Prediction
    ### Smart Real Estate Price Estimator

    Enter property details to estimate its price using Machine Learning.
    """)

    history_state = gr.State("")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Property Details")

            area = gr.Number(label="Area (sq. ft.)", value=1200, minimum=1)
            bedrooms = gr.Number(label="Bedrooms", value=3, precision=0, minimum=1)
            bathrooms = gr.Number(label="Bathrooms", value=2, precision=0, minimum=1)
            age = gr.Number(label="Property Age (years)", value=5, precision=0, minimum=0)

            predict_button = gr.Button(
                "🔍 Predict House Price",
                variant="primary"
            )

        with gr.Column():
            gr.Markdown("### Prediction Result")

            output = gr.Textbox(
                label="Estimated House Price",
                interactive=False
            )

    gr.Markdown("### 📋 Prediction History")

    history_output = gr.Textbox(
        label="Previous Predictions",
        lines=8,
        interactive=False
    )

    predict_button.click(
        fn=predict_price,
        inputs=[area, bedrooms, bathrooms, age, history_state],
        outputs=[output, history_state, history_output]
    )

    gr.Markdown("### 📥 Export Predictions")

    with gr.Row():
        export_button = gr.Button("Download CSV")
        clear_button = gr.Button("🗑️ Clear History", variant="stop")

    download_file = gr.File(label="Download Your CSV")

    export_button.click(
        fn=export_history,
        inputs=history_state,
        outputs=download_file
    )

    clear_button.click(
        fn=clear_history,
        inputs=[],
        outputs=[history_state, history_output, output, download_file]
    )


if __name__ == "__main__":
    demo.launch()

