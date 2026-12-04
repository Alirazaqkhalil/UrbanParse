# Publish UrbanParse to GitHub

## Before upload

1. Download and extract `UrbanParse_GitHub_Ready.zip` to an `UrbanParse` folder.
2. Check `.gitignore` exists. No BDD100K raw data or `.pt` weights are included.
3. If the code or results contain material you do not wish to share, remove it
   before posting. Do **not** put HF_TOKEN, GitHub PAT, Drive links or secrets in
   any committed file.
4. Edit the README placeholders for your GitHub username only after the repo
   exists. Decide who should be named as author; the package uses a neutral
   contributor label, not an invented identity.

## Easy Windows path: GitHub Desktop

1. Sign into GitHub Desktop.
2. File > Add local repository > Choose the extracted UrbanParse folder.
3. If prompted that the folder isn't a Git repository, select the option to
   create one in that folder (or File > New Repository with this folder).
4. Commit all source files (`Initial UrbanParse source release`).
5. Click **Publish repository**, choose name `UrbanParse`, choose Public and
   confirm. Do not include ignored `.pt` or dataset files.
6. Open the published repository website. Verify README, folder tree and Actions.

## Alternative: terminal from the extracted repo folder

Create an empty PUBLIC `UrbanParse` repository at https://github.com/new
WITHOUT pre-initializing README, .gitignore or license, because the folder
already contains those files. Then:

```bash
git init
git add .
git status
git commit -m "Initial UrbanParse release"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/UrbanParse.git
git push -u origin main
```

Use GitHub's authentication flow or a credential manager; GitHub passwords are
not accepted for HTTPS Git pushes. You must replace `YOUR_GITHUB_USERNAME`.

## Where do weights live?

Upload actual three `*_best.pt` files to a MODEL repository on Hugging Face.
See `docs/DEPLOYMENT.md`, including the uploader's safe dry-run mode.

**Do not publish a GitHub link claiming the app works from a remote model repo
until the Hugging Face model files really exist.**
