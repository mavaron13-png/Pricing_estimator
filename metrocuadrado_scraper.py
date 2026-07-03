#!/usr/bin/env python3
"""
metrocuadrado_scraper.py

Scraper básico para extraer resultados embebidos en HTML/Next.js de Metrocuadrado
y guardarlos en MongoDB.

Campos guardados:
- title
- midinmueble
- mvalorventa
- marea
- mareac
- categoria

Uso:
    pip install requests beautifulsoup4 pymongo python-dotenv
    python metrocuadrado_scraper.py

Variables de entorno opcionales:
    MONGO_URI="mongodb://localhost:27017"
    MONGO_DB="metrocuadrado"
    MONGO_COLLECTION="inmuebles"
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from pymongo import MongoClient, UpdateOne
from pymongo.collection import Collection

logger = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


BASE_URL = "https://www.metrocuadrado.com"

SEARCH_URL = (
    "/bodega/venta/usado/bogota/jorge-eliecer-gaitan/"
    "?search=save&from=0"
)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "metrocuadrado")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "inmuebles")

REQUEST_TIMEOUT = 30
SLEEP_SECONDS = 2

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "es-CO,es;q=0.9,en;q=0.8",
    "Cache-Control": "no-cache",
}


def fetch_html(url: str) -> str:
    """Descarga el HTML de una URL pública."""
    response = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.text


def _balanced_json_from_index(text: str, start_index: int) -> Optional[str]:
    """
    Extrae un objeto JSON balanceado desde text[start_index] == '{'.

    Esto sirve porque el payload de Next/RSC suele venir escapado dentro de scripts,
    no siempre como JSON bonito listo para llorar de felicidad.
    """
    if start_index < 0 or start_index >= len(text) or text[start_index] != "{":
        return None

    depth = 0
    in_string = False
    escape = False

    for i in range(start_index, len(text)):
        char = text[i]

        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start_index : i + 1]

    return None


def _decode_candidate(raw: str) -> str:
    """
    Decodifica escapes frecuentes encontrados dentro de scripts HTML.
    """
    decoded = html.unescape(raw)

    # Cuando el contenido viene con escapes tipo \" dentro del stream.
    try:
        decoded = decoded.encode("utf-8").decode("unicode_escape")
    except Exception:
        pass

    return decoded


def extract_initial_results(html_text: str) -> List[Dict[str, Any]]:
    """
    Busca initialResults.results dentro del HTML/stream de Next.js.

    Estrategia:
    1. Parsear scripts.
    2. Buscar la aparición de "initialResults".
    3. Desde ahí encontrar el objeto JSON asociado.
    4. Extraer results[].
    """
    soup = BeautifulSoup(html_text, "html.parser")
    script_texts = [script.get_text(" ", strip=False) for script in soup.find_all("script")]
    search_space = "\n".join(script_texts) + "\n" + html_text

    decoded = _decode_candidate(search_space)

    # Patrón directo: "initialResults": { ... }
    matches = list(re.finditer(r'"initialResults"\s*:\s*\{', decoded))
    if not matches:
        # Variante sin comillas, por si aparece como JS object y no JSON estricto.
        matches = list(re.finditer(r'initialResults\s*:\s*\{', decoded))

    for match in matches:
        object_start = decoded.find("{", match.end() - 1)
        if object_start == -1:
            continue

        json_blob = _balanced_json_from_index(decoded, object_start)
        if not json_blob:
            continue

        try:
            initial_results = json.loads(json_blob)
        except json.JSONDecodeError:
            # Intento de rescate cuando quedan caracteres escapados raros.
            cleaned = json_blob.replace('\\"', '"')
            try:
                initial_results = json.loads(cleaned)
            except json.JSONDecodeError:
                continue

        results = initial_results.get("results")
        if isinstance(results, list):
            return results

    raise ValueError(
        "No pude extraer initialResults.results del HTML. "
        "Puede haber cambiado el formato de Next/RSC o la página devolvió un challenge."
    )


def _coerce_numeric(value: Any) -> Optional[float]:
    """
    Convierte un valor crudo a float, devolviendo None (sin excepción) si no puede
    interpretarse como número real. Usado para campos numéricos que pueden llegar
    como strings, None, o valores malformados desde el payload JSON.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if not cleaned:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def normalize_property(item: Dict[str, Any], source_url: str) -> Dict[str, Any]:
    """
    Normaliza los campos solicitados, coercionando los campos numéricos a `float`
    y dejándolos en `None` (con warning) si no se pueden interpretar como número.
    """
    numeric_fields = {
        "mvalorventa": item.get("mvalorventa"),
        "marea": item.get("marea"),
        "mareac": item.get("mareac"),
    }
    coerced = {name: _coerce_numeric(raw) for name, raw in numeric_fields.items()}

    for name, raw in numeric_fields.items():
        if raw is not None and coerced[name] is None:
            logger.warning(
                "No se pudo convertir el campo %r (valor=%r) a número para midinmueble=%r",
                name, raw, item.get("midinmueble"),
            )

    return {
        "title": item.get("title"),
        "midinmueble": item.get("midinmueble"),
        "mvalorventa": coerced["mvalorventa"],
        "marea": coerced["marea"],
        "mareac": coerced["mareac"],
        "categoria": item.get("categoria"),
        "source_url": source_url,
        "scraped_at": datetime.now(timezone.utc),
    }


def get_collection() -> Collection:
    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB]
    return db[MONGO_COLLECTION]


def upsert_properties(collection: Collection, properties: Iterable[Dict[str, Any]]) -> int:
    """
    Guarda con upsert usando midinmueble como llave natural.
    Si midinmueble no existe, no lo inserta porque guardar basura en Mongo
    ya lo hacen suficientes startups sin nuestra ayuda.
    """
    operations = []

    for prop in properties:
        midinmueble = prop.get("midinmueble")
        if not midinmueble:
            continue

        operations.append(
            UpdateOne(
                {"midinmueble": midinmueble},
                {"$set": prop},
                upsert=True,
            )
        )

    if not operations:
        return 0

    result = collection.bulk_write(operations, ordered=False)
    return result.upserted_count + result.modified_count


def scrape_search_url(search_url: str) -> List[Dict[str, Any]]:
    full_url = urljoin(BASE_URL, search_url)
    html_text = fetch_html(full_url)
    raw_results = extract_initial_results(html_text)

    normalized = [
        normalize_property(item, source_url=full_url)
        for item in raw_results
    ]

    return normalized


def main() -> None:
    print(f"Scraping: {urljoin(BASE_URL, SEARCH_URL)}")

    properties = scrape_search_url(SEARCH_URL)
    print(f"Propiedades extraídas: {len(properties)}")

    collection = get_collection()
    saved_count = upsert_properties(collection, properties)
    print(f"Registros guardados/actualizados en MongoDB: {saved_count}")

    time.sleep(SLEEP_SECONDS)


if __name__ == "__main__":
    main()
