# Trained weights (not stored in Git)

Place these **original trained best checkpoints** here:

- `unet_resnet34_best.pt`
- `deeplabv3_resnet50_best.pt`
- `segformer_b0_best.pt`

They were created by the Google Colab experiments and must contain a `model`
state dictionary; SegFormer also needs `config` from the original checkpoint.

Use your Google Drive folder `MyDrive/UrbanParse/checkpoints/`. Do NOT upload
`latest.pt` training-state files or 1+ GB datasets into GitHub.

When the weights are separately published to a Hugging Face **model** repository,
any user may set `URBANPARSE_MODEL_REPO=OWNER/UrbanParse` (real repo ID) or use
`--hf-repo OWNER/UrbanParse` with the prediction CLI for automatic download.

**Publication is not automatic.** Please review BDD100K and upstream pretrained
weight licenses before publicly redistributing trained files.
