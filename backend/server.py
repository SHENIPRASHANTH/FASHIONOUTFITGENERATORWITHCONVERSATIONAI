import logging
import uvicorn
from fastapi import FastAPI, APIRouter
from fastapi.staticfiles import StaticFiles
from rich.logging import RichHandler
import os

FORMAT = "%(message)s"
logging.basicConfig(level=logging.INFO, format=FORMAT, datefmt="[%X]", handlers=[RichHandler()])

log = logging.getLogger("rich")
log.info("[red]APP started", extra={"markup": True})

desc = """

## components
 - outfit generator
"""

from fastapi.middleware.cors import CORSMiddleware
app = FastAPI(
    title="neytiri",
    description=desc,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from main import endpoint_router

app.include_router(endpoint_router)

# Mount the local image directory as /images
# This allows the frontend to access images via http://localhost:8122/images/{id}.jpg
images_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "downloaded_images2")
if os.path.exists(images_dir):
    app.mount("/images", StaticFiles(directory=images_dir), name="images")
    log.info(f"[green]Static images mounted from {images_dir}", extra={"markup": True})
else:
    log.warning(f"[yellow]Images directory not found at {images_dir}", extra={"markup": True})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8122)
