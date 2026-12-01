# =====================================================
# INVERTA - IMAGE COLLECTION PIPELINE
# =====================================================
# Sources:
#   - Unsplash API
#   - Wikimedia Commons API
#
# Notes:
#   - Pixabay remains disabled pending authorization.
#   - Wikimedia results are paginated.
#   - Existing IDs and SHA256 hashes are checked.
#   - Metadata is saved after every successful download.
#   - Wikimedia downloads stop for the current run if HTTP 429 occurs.
# =====================================================

import os
import re
import time
import html
import hashlib
import logging
import requests
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import quote
from dotenv import load_dotenv
from PIL import Image
from io import BytesIO
from threading import Lock


# =====================================================
# 1. CONFIGURATION
# =====================================================

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parents[1]

load_dotenv(ROOT_DIR / ".env")

UNSPLASH_KEY = os.getenv("UNSPLASH_ACCESS_KEY")
PIXABAY_KEY = os.getenv("PIXABAY_API_KEY")

CATEGORIES = [
    "landscape",
    "portrait",
    "architecture",
    "nature",
    "street",
]

# Number of NEW images to collect per category/source.
UNSPLASH_TARGET_PER_CATEGORY = 10
WIKIMEDIA_TARGET_PER_CATEGORY = 20

# Wikimedia searches 50 results per API page.
# Up to 3 pages = up to 150 candidates inspected per category.
WIKIMEDIA_PAGE_SIZE = 50
WIKIMEDIA_MAX_PAGES = 3

# Unsplash allows up to 30 results per page.
UNSPLASH_PAGE_SIZE = 30
UNSPLASH_MAX_PAGES = 3

# One download at a time is safest for this laptop.
# Wikimedia requests are also spaced out.
WIKIMEDIA_REQUEST_DELAY = 1.2
MAX_DOWNLOAD_RETRIES = 2

# Minimum original dimensions for candidate photographs.
MIN_IMAGE_WIDTH = 600
MIN_IMAGE_HEIGHT = 600
MIN_IMAGE_PIXELS = 500_000

# Pixabay bulk collection remains disabled until the intended
# machine-learning dataset use is explicitly authorized.
ENABLE_PIXABAY = False

RAW_DIR = ROOT_DIR / "data" / "raw_image"
METADATA_DIR = ROOT_DIR / "data" / "metadata"
CSV_PATH = METADATA_DIR / "images.csv"

SOURCES = ["unsplash", "wikimedia"]

for source in SOURCES:
    (RAW_DIR / source).mkdir(parents=True, exist_ok=True)

METADATA_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOGGING AND HTTP SESSION
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

logger = logging.getLogger("INVERTA")

HEADERS = {
    "User-Agent": (
        "INVERTAImageCollection/1.0 "
        "(educational image dataset project)"
    )
}

session = requests.Session()
session.headers.update(HEADERS)

download_lock = Lock()
metadata_lock = Lock()
wikimedia_state_lock = Lock()

# Once Wikimedia returns 429, stop sending more Wikimedia
# download requests in this run. This avoids repeated rate limits.
WIKIMEDIA_BLOCKED = False
LAST_WIKIMEDIA_REQUEST = 0.0


# =====================================================
# 3. METADATA
# =====================================================

COLUMNS = [
    "image_id",
    "source",
    "category",
    "image_url",
    "image_path",
    "photographer",
    "license",
    "license_url",
    "source_page",
    "width",
    "height",
    "download_date",
    "sha256",
]


def load_metadata():
    if not CSV_PATH.exists():
        return []

    try:
        df = pd.read_csv(CSV_PATH)
        for column in COLUMNS:
            if column not in df.columns:
                df[column] = None

        return df[COLUMNS].to_dict("records")

    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        logger.warning(
            f"Could not read existing metadata CSV: {error}"
        )
        return []


metadata_records = load_metadata()

existing_ids = {
    str(row["image_id"])
    for row in metadata_records
    if pd.notna(row.get("image_id"))
}

existing_hashes = {
    str(row["sha256"])
    for row in metadata_records
    if pd.notna(row.get("sha256"))
}


def save_metadata():
    """Save metadata atomically to reduce risk of CSV corruption."""
    with metadata_lock:
        df = pd.DataFrame(metadata_records, columns=COLUMNS)

        temp_path = CSV_PATH.with_name(
            CSV_PATH.stem + "_temp.csv"
        )

        df.to_csv(
            temp_path,
            index=False,
            encoding="utf-8-sig"
        )

        os.replace(temp_path, CSV_PATH)


# =====================================================
# 4. COMMON HELPERS
# =====================================================

def normalize_image(
    image_id,
    source,
    category,
    image_url,
    photographer="Unknown",
    license_name="Unknown",
    license_url="",
    source_page="",
    width=None,
    height=None,
    download_location=None,
):
    return {
        "image_id": str(image_id),
        "source": source,
        "category": category,
        "image_url": image_url,
        "photographer": photographer,
        "license": license_name,
        "license_url": license_url,
        "source_page": source_page,
        "width": width,
        "height": height,
        "download_location": download_location,
    }


def clean_html(value):
    value = re.sub(r"<[^>]+>", " ", str(value or ""))
    return html.unescape(value).strip()


def record_id_for(image):
    return f'{image["source"]}_{image["image_id"]}'


def has_existing_file(source, image_id):
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(image_id))
    folder = RAW_DIR / source

    return any(folder.glob(f"{source}_{safe_id}.*"))


def is_existing_image(source, image_id):
    record_id = f"{source}_{image_id}"

    if record_id in existing_ids:
        return True

    return has_existing_file(source, image_id)


# =====================================================
# 5. UNSPLASH API
# =====================================================

def fetch_unsplash(category):
    if not UNSPLASH_KEY:
        logger.warning("Unsplash API key missing.")
        return []

    url = "https://api.unsplash.com/search/photos"
    images = []
    seen_ids = set()

    for page_number in range(1, UNSPLASH_MAX_PAGES + 1):

        if len(images) >= UNSPLASH_TARGET_PER_CATEGORY:
            break

        params = {
            "query": category,
            "per_page": UNSPLASH_PAGE_SIZE,
            "page": page_number,
            "client_id": UNSPLASH_KEY,
        }

        try:
            response = session.get(
                url,
                params=params,
                timeout=(10, 25),
            )
            response.raise_for_status()

            results = response.json().get("results", [])

            if not results:
                break

            for photo in results:
                photo_id = str(photo.get("id", ""))

                if not photo_id or photo_id in seen_ids:
                    continue

                seen_ids.add(photo_id)

                if is_existing_image("unsplash", photo_id):
                    continue

                urls = photo.get("urls", {})
                links = photo.get("links", {})

                image_url = urls.get("regular") or urls.get("small")

                if not image_url:
                    continue

                images.append(
                    normalize_image(
                        image_id=photo_id,
                        source="unsplash",
                        category=category,
                        image_url=image_url,
                        photographer=photo.get(
                            "user", {}
                        ).get("name", "Unknown"),
                        license_name="Unsplash License",
                        license_url="https://unsplash.com/license",
                        source_page=links.get("html", ""),
                        width=photo.get("width"),
                        height=photo.get("height"),
                        download_location=links.get(
                            "download_location"
                        ),
                    )
                )

                if len(images) >= UNSPLASH_TARGET_PER_CATEGORY:
                    break

        except requests.RequestException as error:
            logger.warning(
                f"  Unsplash error ({category}, page {page_number}): "
                f"{error}"
            )
            break

    logger.info(
        f"  Unsplash | {category}: "
        f"{len(images)} new candidates fetched"
    )

    return images


# =====================================================
# 6. WIKIMEDIA COMMONS FILTERING
# =====================================================

# These words strongly suggest that the file itself is artwork,
# a diagram, or another non-photographic asset. The filter uses
# file title and descriptive metadata, so it is intentionally
# conservative rather than relying on MIME type alone.
NON_PHOTO_TERMS = (
    "painting",
    "oil on canvas",
    "watercolour",
    "watercolor",
    "illustration",
    "digital art",
    "drawing",
    "sketch",
    "cartoon",
    "comic",
    "engraving",
    "etching",
    "lithograph",
    "woodcut",
    "poster",
    "diagram",
    "map",
    "logo",
    "icon",
    "coat of arms",
    "screenshot",
    "computer generated",
    "3d render",
    "rendering",
    "graphic design",
)


def looks_like_non_photo(title, extmetadata):
    description = clean_html(
        extmetadata.get("ImageDescription", {}).get("value", "")
    )

    object_name = clean_html(
        extmetadata.get("ObjectName", {}).get("value", "")
    )

    text_to_check = (
        f"{title} {description} {object_name}"
    ).lower()

    return any(
        term in text_to_check
        for term in NON_PHOTO_TERMS
    )


def get_wikimedia_metadata(extmetadata, key):
    return clean_html(
        extmetadata.get(key, {}).get("value", "")
    )


# =====================================================
# 7. WIKIMEDIA COMMONS API WITH PAGINATION
# =====================================================

def fetch_wikimedia(category):
    url = "https://commons.wikimedia.org/w/api.php"

    images = []
    seen_titles = set()
    continuation = {}

    logger.info(
        f"  Wikimedia | {category}: searching up to "
        f"{WIKIMEDIA_MAX_PAGES * WIKIMEDIA_PAGE_SIZE} candidates"
    )

    headers = {
        "User-Agent": (
            "INVERTAImageCollection/1.0 "
            "(educational image dataset project)"
        )
    }

    for page_number in range(1, WIKIMEDIA_MAX_PAGES + 1):

        if len(images) >= WIKIMEDIA_TARGET_PER_CATEGORY:
            break

        params = {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{category} filetype:bitmap",
            "gsrnamespace": 6,
            "gsrlimit": WIKIMEDIA_PAGE_SIZE,
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1600,
            "format": "json",
        }

        # MediaWiki continuation values must be passed back
        # exactly as returned by the previous API response.
        params.update(continuation)

        try:
            response = session.get(
                url,
                params=params,
                headers=headers,
                timeout=(10, 30),
            )
            response.raise_for_status()

            data = response.json()
            pages = data.get("query", {}).get("pages", {})

            logger.info(
                f"    Search page {page_number}: "
                f"{len(pages)} results"
            )

            for page in pages.values():

                title = page.get("title", "")

                if not title or title in seen_titles:
                    continue

                seen_titles.add(title)

                image_info = page.get("imageinfo", [])

                if not image_info:
                    continue

                info = image_info[0]
                mime = info.get("mime", "")

                if mime not in {
                    "image/jpeg",
                    "image/png",
                    "image/webp",
                }:
                    continue

                width = info.get("width") or 0
                height = info.get("height") or 0

                if width < MIN_IMAGE_WIDTH:
                    continue

                if height < MIN_IMAGE_HEIGHT:
                    continue

                if width * height < MIN_IMAGE_PIXELS:
                    continue

                extmetadata = info.get("extmetadata", {})

                # Reject obvious paintings, illustrations,
                # diagrams, maps, and graphic assets.
                if looks_like_non_photo(title, extmetadata):
                    continue

                license_name = get_wikimedia_metadata(
                    extmetadata,
                    "LicenseShortName",
                )

                license_url = get_wikimedia_metadata(
                    extmetadata,
                    "LicenseUrl",
                )

                # Keep only files with identifiable license metadata.
                if not license_name:
                    continue

                if not license_url:
                    if "public domain" not in license_name.lower():
                        continue
                    license_url = "Public domain"

                image_id = title.replace("File:", "", 1)

                if is_existing_image("wikimedia", image_id):
                    continue

                # Prefer the 1600px thumbnail to reduce bandwidth
                # and avoid repeatedly hitting original-file servers.
                image_url = (
                    info.get("thumburl")
                    or info.get("url")
                )

                if not image_url:
                    continue

                artist = get_wikimedia_metadata(
                    extmetadata,
                    "Artist",
                )

                source_page = (
                    "https://commons.wikimedia.org/wiki/"
                    + quote(title.replace(" ", "_"), safe=":_")
                )

                images.append(
                    normalize_image(
                        image_id=image_id,
                        source="wikimedia",
                        category=category,
                        image_url=image_url,
                        photographer=artist or "Unknown",
                        license_name=license_name,
                        license_url=license_url,
                        source_page=source_page,
                        width=width,
                        height=height,
                    )
                )

                if len(images) >= WIKIMEDIA_TARGET_PER_CATEGORY:
                    break

            continuation = data.get("continue", {})

            if not continuation:
                break

        except requests.RequestException as error:
            logger.warning(
                f"  Wikimedia search error ({category}, "
                f"page {page_number}): {error}"
            )
            break

        except (KeyError, ValueError, TypeError) as error:
            logger.warning(
                f"  Wikimedia data error ({category}): {error}"
            )
            break

    logger.info(
        f"  Wikimedia | {category}: "
        f"{len(images)} new usable candidates fetched"
    )

    return images


# =====================================================
# 8. PIXABAY API ADAPTER
# =====================================================

def fetch_pixabay(category):
    if not ENABLE_PIXABAY:
        logger.info(
            "  Pixabay skipped: bulk collection remains disabled "
            "pending usage authorization."
        )
        return []

    if not PIXABAY_KEY:
        logger.warning("  Pixabay API key missing.")
        return []

    # Implement only after confirming that the intended
    # ML-dataset collection workflow is permitted.
    return []


# =====================================================
# 9. WIKIMEDIA REQUEST PACING
# =====================================================

def wait_for_wikimedia_slot():
    global LAST_WIKIMEDIA_REQUEST

    with wikimedia_state_lock:
        elapsed = time.monotonic() - LAST_WIKIMEDIA_REQUEST
        wait_time = WIKIMEDIA_REQUEST_DELAY - elapsed

        if wait_time > 0:
            time.sleep(wait_time)

        LAST_WIKIMEDIA_REQUEST = time.monotonic()


# =====================================================
# 10. DOWNLOAD IMAGE
# =====================================================

def download_image(image):
    global WIKIMEDIA_BLOCKED

    image_id = image["image_id"]
    source = image["source"]
    record_id = record_id_for(image)

    safe_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        str(image_id),
    )

    filename = f"{source}_{safe_id}"
    filepath = RAW_DIR / source / f"{filename}.jpg"

    with download_lock:
        if record_id in existing_ids:
            return "skipped"

        if has_existing_file(source, image_id):
            return "skipped"

    if source == "wikimedia" and WIKIMEDIA_BLOCKED:
        return "rate_limited"

    try:
        # Unsplash requires triggering its download endpoint
        # when a photo is selected for downloading.
        if source == "unsplash":
            download_location = image.get("download_location")

            if download_location:
                tracking_response = session.get(
                    download_location,
                    params={"client_id": UNSPLASH_KEY},
                    timeout=(10, 20),
                )
                tracking_response.raise_for_status()

        response = None

        for attempt in range(MAX_DOWNLOAD_RETRIES):

            if source == "wikimedia":
                if WIKIMEDIA_BLOCKED:
                    return "rate_limited"

                wait_for_wikimedia_slot()

            response = session.get(
                image["image_url"],
                timeout=(10, 40),
            )

            # Stop Wikimedia downloads for this run if rate-limited.
            # Do not repeatedly wait 120 seconds for every file.
            if source == "wikimedia" and response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "")

                with wikimedia_state_lock:
                    WIKIMEDIA_BLOCKED = True

                response.close()

                logger.warning(
                    "\n  Wikimedia returned HTTP 429. "
                    f"Retry-After: {retry_after or 'not provided'}. "
                    "Remaining Wikimedia downloads are paused for this run. "
                    "Try again later."
                )

                return "rate_limited"

            try:
                response.raise_for_status()
                break

            except requests.RequestException:
                response.close()

                if attempt == MAX_DOWNLOAD_RETRIES - 1:
                    raise

                time.sleep(1.5 * (attempt + 1))

        content_type = response.headers.get(
            "Content-Type",
            "",
        ).lower()

        if not content_type.startswith("image/"):
            raise ValueError(
                f"Response is not an image: {content_type}"
            )

        image_bytes = response.content

        # Verify image integrity and read actual format.
        with Image.open(BytesIO(image_bytes)) as img:
            img.verify()

        with Image.open(BytesIO(image_bytes)) as img:
            width, height = img.size
            image_format = img.format

        extensions = {
            "JPEG": ".jpg",
            "PNG": ".png",
            "WEBP": ".webp",
        }

        extension = extensions.get(image_format)

        if not extension:
            raise ValueError(
                f"Unsupported image format: {image_format}"
            )

        filepath = filepath.with_suffix(extension)

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        with download_lock:

            if record_id in existing_ids:
                return "skipped"

            if image_hash in existing_hashes:
                return "duplicate"

            filepath.write_bytes(image_bytes)

            record = {
                "image_id": record_id,
                "source": source,
                "category": image["category"],
                "image_url": image["image_url"],
                "image_path": str(
                    filepath.relative_to(ROOT_DIR)
                ),
                "photographer": image["photographer"],
                "license": image["license"],
                "license_url": image["license_url"],
                "source_page": image["source_page"],
                "width": width,
                "height": height,
                "download_date": datetime.now(
                    timezone.utc
                ).isoformat(),
                "sha256": image_hash,
            }

            metadata_records.append(record)
            existing_ids.add(record_id)
            existing_hashes.add(image_hash)

            # Save immediately so a shutdown does not lose
            # metadata for successfully downloaded images.
            save_metadata()

        return "downloaded"

    except requests.RequestException as error:
        logger.warning(
            f"\n  Download failed: {filename} | {error}"
        )
        return "failed"

    except Exception as error:
        logger.warning(
            f"\n  Download failed: {filename} | {error}"
        )
        return "failed"


# =====================================================
# 11. MAIN PIPELINE
# =====================================================

def main():
    all_images = []

    stats = {
        "downloaded": 0,
        "skipped": 0,
        "duplicate": 0,
        "failed": 0,
        "rate_limited": 0,
    }

    logger.info("=" * 55)
    logger.info("       INVERTA IMAGE COLLECTION PIPELINE")
    logger.info("=" * 55)
    logger.info(f"Project directory : {ROOT_DIR}")
    logger.info(f"Image directory   : {RAW_DIR}")
    logger.info(f"Metadata file     : {CSV_PATH}")
    logger.info(f"Existing records  : {len(metadata_records)}")

    # -------------------------------------------------
    # STEP 1: FETCH API CANDIDATES
    # -------------------------------------------------

    for category in CATEGORIES:
        logger.info("\n" + "=" * 45)
        logger.info(f"CATEGORY: {category.upper()}")
        logger.info("=" * 45)

        all_images.extend(fetch_unsplash(category))

        all_images.extend(fetch_pixabay(category))

        all_images.extend(fetch_wikimedia(category))

    logger.info(
        f"\nTotal new candidates fetched: {len(all_images)}"
    )

    # -------------------------------------------------
    # STEP 2: DOWNLOAD SEQUENTIALLY
    # -------------------------------------------------

    logger.info("\nStarting controlled downloads...\n")

    total = len(all_images)

    for index, image in enumerate(all_images, start=1):
        result = download_image(image)
        stats[result] += 1

        print(
            f"\rProcessed: {index}/{total} | "
            f"Downloaded: {stats['downloaded']} | "
            f"Failed: {stats['failed']} | "
            f"Rate limited: {stats['rate_limited']}",
            end="",
            flush=True,
        )

    # Save once more at the end.
    save_metadata()

    # -------------------------------------------------
    # STEP 3: FINAL REPORT
    # -------------------------------------------------

    print("\n\n" + "=" * 55)
    print("             COLLECTION SUMMARY")
    print("=" * 55)

    print("Fetched candidates :", len(all_images))
    print("Downloaded         :", stats["downloaded"])
    print("Skipped            :", stats["skipped"])
    print("Duplicates         :", stats["duplicate"])
    print("Failed             :", stats["failed"])
    print("Rate limited       :", stats["rate_limited"])

    print("-" * 55)
    print("Final dataset      :", len(metadata_records))

    print("\nImages by category:")

    if metadata_records:
        category_counts = (
            pd.DataFrame(metadata_records)["category"]
            .value_counts()
        )

        for category in CATEGORIES:
            print(
                f"  {category.capitalize():15} : "
                f"{int(category_counts.get(category, 0))}"
            )

    print("-" * 55)
    print("Image folder :", RAW_DIR)
    print("Metadata     :", CSV_PATH)
    print("=" * 55)


# =====================================================
# 12. EXECUTION
# =====================================================

if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("\n\nCollection interrupted by user.")
        print("Saving metadata before exit...")
        save_metadata()

    finally:
        session.close()
