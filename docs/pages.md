# GitHub Pages deployment

[Back to LatentLens](../README.md)

The repository builds one static HTML document with embedded weights, validation examples, scripts, styles and reference reports. It works from a subdirectory or a local file. No application server, token or external model host is needed at runtime.

## Preview the exact artifact

Run from the repository root with Python 3.12 and Node.js 24.

```sh
python -m pip install -r requirements-repro.txt -e .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.site
npm ci --ignore-scripts
npx playwright install chromium
npm test
```

Open `build/site/index.html` locally. To use an installed Chrome browser for the test, run `BROWSER_CHANNEL=chrome npm test`. The site builder rejects unexpected files in the output directory. The browser test checks the packaged page offline, including model inference, noise controls, drawing, uploading, gradients, t-SNE, JSON export and small-screen layout.

## Publish when ready

1. Review the references, data provenance and group attribution before making the repository public.
2. After the repository exists on GitHub with the workflow on `main`, select **Settings → Pages → Source → GitHub Actions**.
3. Under **Actions → LatentLens CI**, choose **Run workflow** on **main**. Enable **Publish the tested main branch to GitHub Pages** and start the workflow.
4. Wait for both jobs and the deployment. Use the URL returned by the **github-pages** environment. Add that confirmed URL to the repository description and README if desired.

Pushes and pull requests run checks without publishing. A manual run with the checkbox off is also a dry run. Re-run with publishing enabled to release a later revision. To restore a previous release, revert the relevant changes on main and deploy that tested revision.

```mermaid
flowchart TD
    A["Push, pull request or manual run"] --> B["Python 3.10 and 3.12 tests"]
    A --> C["Build static dashboard"]
    C --> D["Chromium offline smoke test"]
    D --> E{"Manual publish on main?"}
    E -->|No| F["Finish without deployment"]
    E -->|Yes| G["Upload build/site only"]
    G --> H["Deploy after all checks pass"]
    B --> H
```

Only the deploy job receives Pages write and identity-token permissions. The site artifact contains the dashboard, including weights and the validation examples it displays. The repository also contains the separate training and validation snapshot. A public repository makes those reference files downloadable independently of Pages.
