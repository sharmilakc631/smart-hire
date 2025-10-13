# Fashion Tech AI — Model Portfolio (Hugging Face Space)

This Space showcases a compact portfolio of Fashion AI capabilities:

- Image captioning using BLIP
- Clothing parsing / segmentation using a SegFormer model fine-tuned for clothes
- Attribute extraction via zero-shot CLIP classification
- Visual recommendations using CLIP (search by image or text over your catalog)

## Demo tabs

- Caption: Generate a short description for an input fashion image
- Parsing / Segmentation: Visualize clothing regions and labels
- Attributes: Predict color, garment type, pattern, sleeve length, neckline, fit
- Recommendations: Build an index from uploaded images (ZIP or multiple files) and query by image or text

## Models

- Captioning: `Salesforce/blip-image-captioning-base`
- Parsing: `mattmdjaga/segformer_b2_clothes`
- Embeddings: `openai/clip-vit-base-patch32`

All models are downloaded automatically at runtime from the Hugging Face Hub.

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Then open http://localhost:7860 in your browser.

## Deploying to Hugging Face Spaces

1. Create an access token on the Hub with write permissions
2. Export `HF_TOKEN` in your shell
3. Use the helper script from this repo to create and upload the Space

```bash
export HF_TOKEN=hf_xxx
python ../../scripts/push_space_to_hub.py \
  --repo-id your-username/fashion-tech-ai-portfolio \
  --space-hardware cpu-basic \
  --private false
```

Notes:
- The Space SDK is Gradio; the entrypoint is `app.py`
- Hardware `cpu-basic` is recommended; GPU will speed up inference if available

## License

See the root `LICENSE` file of your repository. Individual model licenses apply as well; review each model card on the Hub.
