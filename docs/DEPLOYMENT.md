# Deployment options

## First: publish code on GitHub, weights on Hugging Face Hub

GitHub is the canonical source repo. Keep `.pt` files out of it.
The Hugging Face Hub is intended to host model files for independent download.

### Publish best checkpoints (review rights beforehand)

From Google Colab after mounting your Drive and copying the public repo locally:

```bash
python -m pip install -e .
python scripts/upload_weights_hf.py \
  --checkpoint-dir /content/drive/MyDrive/UrbanParse/checkpoints \
  --repo-id YOUR_HF_USERNAME/UrbanParse
```

This is a **dry run**. Check the three displayed epochs and mIoUs, the source
licenses, and any model card details. Authenticate with `hf auth login` (do not
paste tokens into published source), then repeat with `--publish` to actually
create and upload to your Hugging Face model repository. The file names are
preserved to support the auto-download feature.

## Later: optional online demo

Run `python -m pip install -e '.[demo]'` and then `python app.py` locally.
For an HF Gradio Space: create a suitable Space (account/plan eligibility
required), copy `app.py`, `src/`, and `pyproject.toml` to the Space; ensure the
runtime installs these dependencies. Set a public Space variable called
`URBANPARSE_MODEL_REPO` to the actual published model repository ID.
Do not store HF_TOKEN in source. Public models do not require a token for download.

Cloud CPU inference works but may be slow (especially DeepLabV3); GPU may be
faster but has hourly cost. The Hugging Face plan and pricing policies can
change; check current rates and account eligibility before activation.

## No need for a permanent cloud server to use models

Once the GitHub repo and weights are public, other people can download and run
the models locally or in their own Colab session without a permanent hosted demo.
