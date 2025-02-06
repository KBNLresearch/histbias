import os
import random
import time

import requests
from celery import Celery
from lxml import etree as ET

# Load Celery configuration
app = Celery("downloader")
app.config_from_object("celeryconfig")

# Ensure data directory exists
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)


@app.task
def download_ocr(url):
    """Download OCR"""

    # And keep Delpher alive..
    time.sleep(random.random())

    filename = url.split(',')[0]
    url = url.split(',')[1]

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = ET.fromstring(response.content)
        with open("data" + os.sep + filename, "a") as f:
            for part in data:
                if part.text:
                    f.write(part.text)
                    f.write('\n')

        return f"Saved: {filename}"
    except requests.RequestException as e:
        return f"Error downloading {url}: {e}"
