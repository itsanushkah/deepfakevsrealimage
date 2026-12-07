"""Gradio app: upload a face image, get a real vs. AI-generated prediction."""

import os

import gradio as gr

from model import UnusableImageError, load_model, open_image, predict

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

def classify(image_path):
    if image_path is None:
        return None
    try:
        image = open_image(image_path)
    except ValueError as e:
        raise gr.Error(str(e))
    except Exception:
        raise gr.Error("Could not read that file as an image.")
    try:
        return predict(model, image)
    except UnusableImageError as e:
        raise gr.Error(str(e))
    finally:
        image.close()


demo = gr.Interface(
    fn=classify,
    # filepath (not "pil"): Gradio would otherwise decode the full-size image itself,
    # and the 512MB instance can't afford the extra copy.
    inputs=gr.Image(type="filepath", label="Upload a face image"),
    outputs=gr.Label(num_top_classes=2, label="Prediction"),
    title="Real vs. AI-Generated Face Detector",
    description=DESCRIPTION,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        footer_links=[],
        max_file_size="20mb",
        ssr_mode=False,
    )
