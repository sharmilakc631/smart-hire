import os
import io
import time
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from transformers import (
    AutoImageProcessor,
    AutoModelForSemanticSegmentation,
    CLIPModel,
    CLIPProcessor,
    pipeline as hf_pipeline,
)
from sklearn.neighbors import NearestNeighbors


# Global device selection
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Lazy-loaded global models
_captioner = None
_segformer_model = None
_segformer_processor = None
_clip_model = None
_clip_processor = None


def get_captioner():
    global _captioner
    if _captioner is None:
        # BLIP image captioning
        _captioner = hf_pipeline(
            "image-to-text",
            model="Salesforce/blip-image-captioning-base",
            device=0 if DEVICE == "cuda" else -1,
        )
    return _captioner


def get_segformer():
    global _segformer_model, _segformer_processor
    if _segformer_model is None or _segformer_processor is None:
        # Human parsing model (clothes segmentation)
        model_id = "mattmdjaga/segformer_b2_clothes"
        _segformer_processor = AutoImageProcessor.from_pretrained(model_id)
        _segformer_model = AutoModelForSemanticSegmentation.from_pretrained(model_id)
        _segformer_model.to(DEVICE)
        _segformer_model.eval()
    return _segformer_model, _segformer_processor


def get_clip():
    global _clip_model, _clip_processor
    if _clip_model is None or _clip_processor is None:
        _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _clip_model.to(DEVICE)
        _clip_model.eval()
        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return _clip_model, _clip_processor


# ---------- Utilities ----------

def pil_to_rgb(image: Image.Image) -> Image.Image:
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def normalize_embeddings(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
    return v / norms


def color_for_class(class_id: int) -> Tuple[int, int, int]:
    # Deterministic bright-ish colors based on class id
    rng = np.random.RandomState(class_id * 97 + 13)
    color = rng.randint(60, 255, size=3)
    return int(color[0]), int(color[1]), int(color[2])


def render_segmentation_overlay(image: Image.Image, mask: np.ndarray, id2label: Dict[int, str], alpha: float = 0.5) -> Tuple[Image.Image, Image.Image, str]:
    """Return overlay image, colorized mask, and HTML legend."""
    image = pil_to_rgb(image)
    w, h = image.size

    # Build colorized mask
    color_mask = Image.new("RGB", (w, h))
    color_pixels = color_mask.load()

    present_labels = set()
    for y in range(h):
        for x in range(w):
            c = int(mask[y, x])
            present_labels.add(c)
            color_pixels[x, y] = color_for_class(c)

    # Blend overlay
    overlay = Image.blend(image, color_mask, alpha=alpha)

    # Legend as HTML
    def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
        return "#%02x%02x%02x" % rgb

    legend_items = []
    for class_id in sorted(present_labels):
        label = id2label.get(int(class_id), f"class_{class_id}")
        color = rgb_to_hex(color_for_class(int(class_id)))
        legend_items.append(
            f'<div style="display:flex;align-items:center;margin:4px 8px 4px 0;">'
            f'<div style="width:14px;height:14px;background:{color};border:1px solid #333;margin-right:6px"></div>'
            f"<span style='font-family:monospace'>{class_id}: {label}</span>"
            f"</div>"
        )

    legend_html = (
        "<div style='display:flex;flex-wrap:wrap'>" + "".join(legend_items) + "</div>"
    )

    return overlay, color_mask, legend_html


# ---------- Model-backed functions ----------

def caption_image(image: Image.Image) -> str:
    image = pil_to_rgb(image)
    captioner = get_captioner()
    out = captioner(image)
    if isinstance(out, list) and len(out) > 0:
        return out[0].get("generated_text", "")
    return ""


def segment_clothes(image: Image.Image) -> Tuple[Image.Image, Image.Image, str]:
    image = pil_to_rgb(image)
    w, h = image.size

    model, processor = get_segformer()

    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(DEVICE)

    with torch.no_grad():
        outputs = model(pixel_values=pixel_values)
        logits = outputs.logits  # [1, num_classes, h/4, w/4]
        upsampled_logits = F.interpolate(
            logits,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        preds = upsampled_logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    overlay, color_mask, legend_html = render_segmentation_overlay(image, preds, id2label)
    return overlay, color_mask, legend_html


ATTR_CATEGORIES: Dict[str, List[str]] = {
    "color": [
        "black", "white", "gray", "silver", "beige", "brown",
        "red", "maroon", "pink", "orange", "yellow",
        "green", "teal", "blue", "navy", "purple",
    ],
    "garment": [
        "t-shirt", "shirt", "blouse", "dress", "jeans", "trousers", "pants",
        "skirt", "shorts", "jacket", "coat", "sweater", "hoodie",
        "sneakers", "heels", "boots", "bag", "hat", "scarf", "sunglasses",
    ],
    "pattern": [
        "solid", "striped", "plaid", "checkered", "polka dot", "floral",
        "graphic", "animal print", "camouflage", "geometric", "logo",
    ],
    "sleeve": [
        "sleeveless", "short sleeve", "three-quarter sleeve", "long sleeve",
    ],
    "neckline": [
        "crew neck", "v-neck", "collar", "turtleneck", "off-shoulder",
    ],
    "fit": [
        "slim fit", "regular fit", "relaxed fit", "oversized",
    ],
}


def build_prompts(category: str, labels: List[str]) -> List[str]:
    if category == "garment":
        return [f"a photo of a {label}" for label in labels]
    if category == "color":
        return [f"a photo of {label} clothing" for label in labels]
    if category == "pattern":
        return [f"a photo of {label} pattern clothing" for label in labels]
    if category == "sleeve":
        return [f"a {label} shirt" for label in labels]
    if category == "neckline":
        return [f"a {label} top" for label in labels]
    if category == "fit":
        return [f"{label} clothing" for label in labels]
    return labels


def classify_attributes(image: Image.Image, top_k: int = 1) -> Dict[str, List[Tuple[str, float]]]:
    image = pil_to_rgb(image)
    model, processor = get_clip()

    inputs = processor(images=image, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

    results: Dict[str, List[Tuple[str, float]]] = {}

    for category, labels in ATTR_CATEGORIES.items():
        prompts = build_prompts(category, labels)
        with torch.no_grad():
            text_inputs = processor(text=prompts, return_tensors="pt", padding=True).to(DEVICE)
            text_features = model.get_text_features(**text_inputs)
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            logits_per_image = image_features @ text_features.t()
            scores = logits_per_image.squeeze(0).detach().cpu().numpy()

        # Top-k indices
        top_indices = np.argsort(-scores)[: max(1, top_k)]
        results[category] = [(labels[i], float(scores[i])) for i in top_indices]

    return results


# ---------- Visual Recommendation Index ----------

@dataclass
class CatalogIndex:
    image_paths: List[str] = field(default_factory=list)
    images: List[Image.Image] = field(default_factory=list)
    embeddings: Optional[np.ndarray] = None  # L2-normalized
    nn_index: Optional[NearestNeighbors] = None

    def clear(self) -> None:
        self.image_paths.clear()
        self.images.clear()
        self.embeddings = None
        self.nn_index = None

    def _compute_image_embeddings(self, batch: List[Image.Image]) -> np.ndarray:
        model, processor = get_clip()
        tensors = processor(images=[pil_to_rgb(im) for im in batch], return_tensors="pt", padding=True)
        tensors = {k: v.to(DEVICE) for k, v in tensors.items()}
        with torch.no_grad():
            feats = get_clip()[0].get_image_features(**tensors)
            feats = feats.detach().cpu().numpy()
        return normalize_embeddings(feats)

    def add_images(self, new_images: List[Tuple[Image.Image, str]]) -> int:
        if not new_images:
            return len(self.images)
        images_only = [pil_to_rgb(im) for im, _ in new_images]
        paths_only = [p for _, p in new_images]

        batch_emb = self._compute_image_embeddings(images_only)

        if self.embeddings is None:
            self.embeddings = batch_emb
        else:
            self.embeddings = np.vstack([self.embeddings, batch_emb])

        self.images.extend(images_only)
        self.image_paths.extend(paths_only)

        # Rebuild NN index
        self.nn_index = NearestNeighbors(metric="cosine")
        self.nn_index.fit(self.embeddings)
        return len(self.images)

    def search_by_image(self, query_image: Image.Image, top_k: int = 8) -> List[Tuple[Image.Image, str]]:
        if self.embeddings is None or self.nn_index is None:
            return []
        query_emb = self._compute_image_embeddings([pil_to_rgb(query_image)])
        distances, indices = self.nn_index.kneighbors(query_emb, n_neighbors=min(top_k, len(self.images)))
        indices = indices[0]
        results = []
        for idx in indices:
            caption = os.path.basename(self.image_paths[int(idx)])
            results.append((self.images[int(idx)], caption))
        return results

    def search_by_text(self, query_text: str, top_k: int = 8) -> List[Tuple[Image.Image, str]]:
        if self.embeddings is None:
            return []
        model, processor = get_clip()
        with torch.no_grad():
            text_inputs = processor(text=[query_text], return_tensors="pt", padding=True).to(DEVICE)
            text_features = model.get_text_features(**text_inputs)
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            text_features = text_features.detach().cpu().numpy()
        # Cosine similarity equals dot product on normalized vectors
        sims = (text_features @ self.embeddings.T)[0]
        top_indices = np.argsort(-sims)[: min(top_k, len(self.images))]
        results = []
        for idx in top_indices:
            caption = os.path.basename(self.image_paths[int(idx)])
            results.append((self.images[int(idx)], caption))
        return results


def load_images_from_zip(zip_bytes: bytes) -> List[Tuple[Image.Image, str]]:
    images: List[Tuple[Image.Image, str]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                with zf.open(name) as f:
                    try:
                        im = Image.open(io.BytesIO(f.read())).convert("RGB")
                        images.append((im, name))
                    except Exception:
                        continue
    return images


def load_images_from_files(files: List[gr.File]) -> List[Tuple[Image.Image, str]]:
    images: List[Tuple[Image.Image, str]] = []
    for f in files or []:
        try:
            with open(f.name, "rb") as fh:
                im = Image.open(io.BytesIO(fh.read())).convert("RGB")
                images.append((im, os.path.basename(f.name)))
        except Exception:
            continue
    return images


# ---------- Gradio UI ----------

def build_ui() -> gr.Blocks:
    index_state = gr.State(CatalogIndex())

    with gr.Blocks(theme=gr.themes.Soft(primary_hue="purple")) as demo:
        gr.Markdown(
            """
            # Fashion Tech AI — Model Portfolio

            - Image captioning (BLIP)
            - Clothing parsing / segmentation (SegFormer clothes)
            - Attribute extraction (zero-shot CLIP)
            - Visual recommendations (CLIP search by image or text)
            """
        )

        with gr.Tab("Caption"):
            cap_in = gr.Image(type="pil", label="Upload fashion image")
            cap_out = gr.Textbox(label="Caption")
            cap_btn = gr.Button("Generate Caption")
            cap_btn.click(fn=caption_image, inputs=cap_in, outputs=cap_out)

        with gr.Tab("Parsing / Segmentation"):
            seg_in = gr.Image(type="pil", label="Upload fashion image")
            seg_btn = gr.Button("Parse Clothing")
            seg_overlay = gr.Image(type="pil", label="Overlay")
            seg_mask = gr.Image(type="pil", label="Mask (colorized)")
            seg_legend = gr.HTML()
            seg_btn.click(fn=segment_clothes, inputs=seg_in, outputs=[seg_overlay, seg_mask, seg_legend])

        with gr.Tab("Attributes"):
            attr_in = gr.Image(type="pil", label="Upload fashion image")
            attr_k = gr.Slider(1, 3, value=1, step=1, label="Top-k per category")
            attr_out = gr.JSON(label="Predicted attributes (label, score)")
            attr_btn = gr.Button("Extract Attributes")
            attr_btn.click(fn=classify_attributes, inputs=[attr_in, attr_k], outputs=attr_out)

        with gr.Tab("Recommendations"):
            gr.Markdown("Build a catalog index from a ZIP or a set of images.")
            with gr.Row():
                zip_input = gr.File(label="Catalog ZIP (images)")
                files_input = gr.File(label="Or select images", file_count="multiple")
            with gr.Row():
                build_btn = gr.Button("Build / Append Index")
                clear_btn = gr.Button("Clear Index")
                index_info = gr.Markdown("No catalog indexed yet.")

            def build_or_append_index(zip_file, file_list, state: CatalogIndex):
                added: List[Tuple[Image.Image, str]] = []
                if zip_file is not None:
                    try:
                        with open(zip_file.name, "rb") as fh:
                            added.extend(load_images_from_zip(fh.read()))
                    except Exception:
                        pass
                if file_list is not None and len(file_list) > 0:
                    added.extend(load_images_from_files(file_list))
                if not added:
                    return state, "No images found in inputs."  # no-op
                total = state.add_images(added)
                return state, f"Indexed images: {total}"

            def clear_index(state: CatalogIndex):
                state.clear()
                return state, "Index cleared."

            build_btn.click(build_or_append_index, inputs=[zip_input, files_input, index_state], outputs=[index_state, index_info])
            clear_btn.click(clear_index, inputs=[index_state], outputs=[index_state, index_info])

            gr.Markdown("Search the catalog by image or text query.")
            with gr.Row():
                q_img = gr.Image(type="pil", label="Query Image")
                q_img_k = gr.Slider(4, 20, value=8, step=1, label="Top-k")
                q_img_btn = gr.Button("Search by Image")
            q_img_results = gr.Gallery(label="Results (image query)").style(grid=4, height="auto")

            def search_by_image_ui(img, k, state: CatalogIndex):
                if img is None:
                    return []
                return state.search_by_image(img, int(k))

            q_img_btn.click(search_by_image_ui, inputs=[q_img, q_img_k, index_state], outputs=q_img_results)

            with gr.Row():
                q_text = gr.Textbox(label="Text Query", placeholder="e.g., red floral dress")
                q_text_k = gr.Slider(4, 20, value=8, step=1, label="Top-k")
                q_text_btn = gr.Button("Search by Text")
            q_text_results = gr.Gallery(label="Results (text query)").style(grid=4, height="auto")

            def search_by_text_ui(text, k, state: CatalogIndex):
                if not text:
                    return []
                return state.search_by_text(text, int(k))

            q_text_btn.click(search_by_text_ui, inputs=[q_text, q_text_k, index_state], outputs=q_text_results)

    return demo


app = build_ui()

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
