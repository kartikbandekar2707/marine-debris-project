# Put Floating Plastic Watch online (free)

Your usual free PHP hosting (InfinityFree) cannot run this: it is a Python (Flask) app. Use one of these instead.

## Option A: Hugging Face Spaces (best free choice: 16 GB RAM, always on, no credit card)
1. Create an account at huggingface.co, then **New Space** -> SDK **Docker** -> **Blank** -> Free CPU.
2. Put these 6 lines at the very top of `README.md` in this folder:

       ---
       title: Floating Plastic Watch
       emoji: 🌊
       colorFrom: pink
       colorTo: blue
       sdk: docker
       app_port: 7860
       ---

3. Upload everything in this folder to the Space (web "Add file" -> Upload files, or `git push`). Every file is under 10 MB, so no Git LFS is needed.
4. Space **Settings -> Variables and secrets**: add a variable `CONTACT_EMAIL` = your email address
   (OpenStreetMap's Nominatim and Overpass require an identifying contact in the User-Agent).
5. Wait for the build (about 3-5 minutes). Your site is at `https://YOUR-NAME-floating-plastic-watch.hf.space`.

## Option B: Render.com (free web service)
1. Push this folder to a GitHub repository.
2. Render -> **New Web Service** -> pick the repo -> Runtime **Docker** -> Free plan.
3. Environment: `CONTACT_EMAIL` = your email. Deploy.
4. The free plan sleeps after ~15 min without visitors (first load then takes ~1 min) and has only 512 MB RAM, so Hugging Face is the safer choice.

## Custom domain
Hugging Face and Render both let you attach your own domain (the domain itself costs money; the site stays free).

## Things to know for a public site
- **Rate limits** are built in (12 analyses and 8 reports per visitor per minute).
- **Saved runs** live in `runs/` on the server; only the newest 200 are kept, and the free servers wipe the disk on restart. That is fine: the report is built right after the analysis.
- **Data terms:** Esri imagery tiles and Open-Meteo are free for non-commercial use (a college project is fine); keep the attribution that is on the page. Natural Earth is public domain; OpenStreetMap needs the credit that is on the page.
- **Be honest on the site:** the debris in the demo is simulated (the page says so).
- GeoTIFF upload needs `rasterio`, which is not installed on the server by default. Remove the upload button or add `rasterio` to `requirements.txt` (it makes the image bigger).

## Test the container on your own PC first (optional)
    docker build -t plastic-watch .
    docker run -p 7860:7860 -e CONTACT_EMAIL=you@example.com plastic-watch
    # open http://localhost:7860
