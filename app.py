"""Gradio app: upload a face image, get a real vs. AI-generated prediction."""

import os

import gradio as gr

from model import load_model, predict

model = load_model()

DESCRIPTION = """
Upload a face image to classify it as **Real** or **AI-generated**.

This model is a ResNet-18 fine-tuned on the [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)
dataset (StyleGAN-generated fakes + real faces), with additional data augmentation
(blur, color jitter, sharpness, random erasing) applied to improve generalization to
image generators the model was never trained on, such as diffusion models. See the
README for full results and methodology, including honest reporting of a mix-in
experiment that looked good but was likely inflated by data leakage.
"""

HIDE_FOOTER_CSS = "footer { display: none !important; }"


def classify(image):
    if image is None:
        return None
    return predict(model, image)


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Upload a face image"),
    outputs=gr.Label(num_top_classes=2, label="Prediction"),
    title="Real vs. AI-Generated Face Detector",
    description=DESCRIPTION,
    flagging_mode="never",
    css=HIDE_FOOTER_CSS,
    show_api=False,
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
