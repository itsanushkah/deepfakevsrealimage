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

**Scope:** built for photorealistic face photos (real photos vs. GAN/diffusion-generated
photos). Illustrations, paintings, and stylized digital art are out of scope and will
give unreliable results.

**Note:** This is a research/portfolio project, not a forensic tool. Predictions can
be wrong, especially on generators very different from the ones seen during training.
"""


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
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
