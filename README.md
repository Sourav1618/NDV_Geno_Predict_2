# NDV genotype predictor

Static website that predicts the Newcastle disease virus (NDV) genotype from the **F gene nucleotide sequence**.
The trained Linear SVM (6-mer TF-IDF, 23 genotypes) is exported to `model.json` and runs fully in the browser,
so it can be hosted free on GitHub Pages. No server, and sequences never leave the user's computer.

## Files
| File | Purpose |
|---|---|
| `index.html` | The website (interface and styling) |
| `ndv-engine.js` | Prediction code (k-mer counting, TF-IDF, SVM scores) |
| `model.json` | Your trained model, exported for the browser |
| `export_model.py` | Rebuilds `model.json` from the `.joblib` file |
| `source/ndv_final_model.joblib` | Original trained model (optional to keep in the repo) |
| `.nojekyll` | Tells GitHub Pages to serve the files as they are |

## Test locally
```bash
python -m http.server 8000      # then open http://localhost:8000
```
(Opening `index.html` by double-click does not work because browsers block loading `model.json` from a file.)

## Retrain / update the model
```bash
pip install joblib numpy scikit-learn
python export_model.py path/to/new_model.joblib
```
Then commit the new `model.json`. Use the same scikit-learn version that saved the model.

## Deploy on GitHub Pages
1. Create a new **public** repository (for example `ndv-genotype-predictor`).
2. Upload all files from this folder (keep the same structure), or use git (below).
3. Repository **Settings > Pages > Build and deployment > Source: Deploy from a branch**, branch `main`, folder `/ (root)`, Save.
4. After about one minute the site is live at `https://YOUR-USERNAME.github.io/ndv-genotype-predictor/`.

```bash
git init
git add .
git commit -m "NDV genotype predictor"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/ndv-genotype-predictor.git
git push -u origin main
```
