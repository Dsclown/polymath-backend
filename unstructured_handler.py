import inspect
import io
import json
import logging
import mimetypes
import os
import re
import subprocess
import traceback
import uuid
import zipfile
from datetime import datetime, timezone
from enum import StrEnum
from functools import wraps
from typing import IO, List, Optional, cast
import configparser

import pdfplumber
from charset_normalizer import detect
# from common import get_context_for_chunk, html_table_to_markdown
from PIL import Image, ImageFile, UnidentifiedImageError
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError
from unstructured.chunking.basic import chunk_elements
from unstructured.documents.elements import Element, Points
from unstructured.partition.auto import partition
from unstructured.staging.base import (
    elements_from_base64_gzipped_json,
    elements_to_dicts,
)
from pymilvus import MilvusClient, DataType

from openai_embeddings import get_openai_embeddings_batch


# Ignore warning: CropBox missing from /Page, defaulting to MediaBox
logging.getLogger().setLevel(logging.ERROR)

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


RESPONSE_LIMIT = 6 * 1024 * 1024 - 1024 * 2


NATIVE_PDF_TEXT_LIMIT = 60
SCAN_CHECK_PAGES = 5
IGNORE_DOCU_SIGN_REGEX = re.compile(
    "DocuSign Envelope ID: [0-9a-fA-F]{8}-([0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}",
    re.IGNORECASE,
)
SCAN_THRESHOLD = 0.8

METADATA_KEYS = [
    "languages",
    "text_as_html",
    "is_continuation",
    "page_number",
    "coordinates",
    "orig_elements",
    "parent_id",
]

class HTTPException(Exception):
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail


DEFAULT_MIMETYPES = (
    "application/pdf,application/msword,image/jpeg,image/png,text/markdown,"
    "text/x-markdown,text/html,"
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document,"
    "application/vnd.openxmlformats-officedocument.presentationml.presentation,"
    "application/vnd.ms-powerpoint,"
    "text/html,message/rfc822,text/plain,image/png,"
    "text/csv,text/x-csv,application/csv,application/x-csv,"
    "text/comma-separated-values,text/x-comma-separated-values,"
    "application/xml,text/xml,text/x-rst,text/prs.fallenstein.rst,"
    "text/tsv,text/tab-separated-values,"
    "application/yaml,"
    "text/x-yaml,"
    "text/yaml,"
    "image/bmp,"
    "image/heic,"
    "image/tiff,"
    "text/org,"
)

if not os.environ.get("UNSTRUCTURED_ALLOWED_MIMETYPES", None):
    os.environ["UNSTRUCTURED_ALLOWED_MIMETYPES"] = DEFAULT_MIMETYPES


def get_true_page_size(mediabox, rotation: int):
    width = mediabox.width
    height = mediabox.height

    # If the rotation is 90 or 270 degrees, swap width and height
    if rotation in (90, 270):
        return height, width
    else:
        return width, height


def correct_bbox(bbox: Points, rotation: int, page_width: float, page_height: float) -> Points:
    """
    Rotate the bounding box coordinates based on the page rotation

    Args:
        bbox: unstructured output bounding box
        rotation: (0, 90, 180, 270)
        page_width: width of the page
        page_height: height of the page

    Returns:
        revised bounding box
    """
    corrected_points = []

    for x, y in bbox:
        if rotation == 90:
            # (x,y) -> (y, W - x)
            new_x = y
            new_y = page_width - x
        elif rotation == 180:
            # (x,y) -> (W - x, H - y)
            new_x = page_width - x
            new_y = page_height - y
        elif rotation == 270:
            # (x,y) -> (H - y, x)
            new_x = page_height - y
            new_y = x
        else:
            return bbox

        corrected_points.append((new_x, new_y))

    return tuple(corrected_points)


def get_pdf_rotation(pdf_path):
    try:
        result = subprocess.run(["pdfinfo", pdf_path], capture_output=True, text=True)
        for line in result.stdout.split("\n"):
            if "Page rot:" in line:
                match = re.search(r"Page rot:\s+(\d+)", line)
                if match:
                    return int(match.group(1))
    except Exception as e:
        print("Error getting PDF rotation", e)
    return 0


def _restore_pdf_layout_system(
    elements: list[Element],
    pdf_reader: PdfReader | None,
    filename,
    strategy,
) -> list[Element]:
    try:
        if not elements or not pdf_reader or not pdf_reader.pages:
            return elements
        coordinates = elements[0].metadata.coordinates
        if coordinates and coordinates.system:
            mediabox = pdf_reader.pages[0].mediabox
            x_scale_ratio = mediabox.width / coordinates.system.width
            conversion_ratio = 72 / 200  # 72 is the default PDF DPI, 200 is pdf_image_dpi
            if int(x_scale_ratio) != 1:
                for element in elements:
                    if element.metadata.coordinates and element.metadata.coordinates.points:
                        if element.metadata.coordinates.system:
                            element.metadata.coordinates.system.width = mediabox.width
                            element.metadata.coordinates.system.height = mediabox.height
                        element.metadata.coordinates.points = tuple(
                            (
                                (round(x * conversion_ratio, 5), round(y * conversion_ratio, 5))
                                for x, y in element.metadata.coordinates.points
                            )
                        )
            rotation = get_pdf_rotation(filename)
            if rotation != 0 and strategy == "ocr_only":
                true_width, true_height = get_true_page_size(mediabox, rotation)
                for element in elements:
                    if element.metadata.coordinates and element.metadata.coordinates.points:
                        element.metadata.coordinates.points = correct_bbox(
                            element.metadata.coordinates.points, rotation, true_width, true_height
                        )
    except Exception as e:
        print(e)
    return elements


def pdf_file_has_tables(file_path: str) -> bool:
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                if page.find_tables():
                    return True
        return False
    except Exception as e:
        print(f"Error checking for tables with pdfplumber: {e}")
        return False


def pipeline_api(
    file: IO[bytes],
    # -- chunking options --
    chunking_strategy: Optional[str] = None,
    combine_under_n_chars: Optional[int] = None,
    max_characters: int | None = None,
    multipage_sections: bool = True,
    new_after_n_chars: Optional[int] = None,
    overlap: int = 0,
    overlap_all: bool = False,
    # ----------------------
    filename: str = "",
    file_content_type: Optional[str] = None,
    encoding: str | None = "utf-8",
    hi_res_model_name: Optional[str] = None,
    include_page_breaks: bool = False,
    ocr_languages: Optional[List[str]] = None,
    skip_infer_table_types: tuple[str, ...] = ("jpg", "png", "heic", "pdf"),
    strategy: str = "auto",
    xml_keep_tags: bool = False,
    languages: Optional[List[str]] = None,
    extract_image_block_types: Optional[List[str]] = None,
    unique_element_ids: Optional[bool] = False,
    starting_page_number: Optional[int] = None,
    extract_table: Optional[bool] = False,
    **__,
) -> list[Element]:
    # if filename.endswith(".msg"):
    #     # Note(yuming): convert file type for msg files
    #     # since fast api might sent the wrong one.
    #     file_content_type = "application/x-ole-storage"
    pdf_reader = None
    if file_content_type == "application/pdf":
        pdf_reader = _check_pdf(file)

    strategy = _validate_strategy(strategy)

    # Parallel mode is set by env variable
    # enable_parallel_mode = os.environ.get("UNSTRUCTURED_PARALLEL_MODE_ENABLED", "false")
    # pdf_parallel_mode_enabled = enable_parallel_mode == "true"
    if starting_page_number is None:
        starting_page_number = 1

    ocr_languages_str = "+".join(ocr_languages) if ocr_languages and len(ocr_languages) else None

    extract_image_block_to_payload = bool(extract_image_block_types)

    if file_content_type == "application/pdf" and extract_table:
        if pdf_file_has_tables(filename):
            skip_infer_table_types = ("jpg", "png", "heic")
    print(f'languages: {languages}, ocr_languages_str: {ocr_languages_str}, file: {inspect.currentframe().f_code.co_filename}, function: {inspect.currentframe().f_code.co_name}, line: {inspect.currentframe().f_lineno}')
    
    # 检测是否为中文文档，如果是中文，则不使用文本匹配分组
    def is_chinese_document(languages_list, ocr_languages_str):
        if not languages_list and not ocr_languages_str:
            return False
        
        chinese_indicators = ['chi_sim', 'chi_tra', 'chinese', 'zh', 'cn']
        
        # 检查 languages 参数
        if languages_list:
            for lang in languages_list:
                if any(chinese in lang.lower() for chinese in chinese_indicators):
                    return True
        
        # 检查 ocr_languages 参数  
        if ocr_languages_str:
            if any(chinese in ocr_languages_str.lower() for chinese in chinese_indicators):
                return True
                
        return False
    
    is_chinese = is_chinese_document(languages, ocr_languages_str)
    print(f'Detected Chinese document: {is_chinese}, setting group_by_ocr_text to {not is_chinese}')
    
    try:
        partition_kwargs = {
            "file": file,
            "metadata_filename": filename,
            "content_type": file_content_type,
            "encoding": encoding,
            "include_page_breaks": include_page_breaks,
            "hi_res_model_name": hi_res_model_name,
            "ocr_languages": ocr_languages_str,
            "skip_infer_table_types": list(skip_infer_table_types),
            "strategy": strategy,
            "xml_keep_tags": xml_keep_tags,
            "languages": languages,
            "chunking_strategy": chunking_strategy,
            "multipage_sections": multipage_sections,
            "combine_text_under_n_chars": combine_under_n_chars,
            "new_after_n_chars": new_after_n_chars,
            "max_characters": max_characters,
            "overlap": overlap,
            "overlap_all": overlap_all,
            "extract_image_block_types": extract_image_block_types,
            "extract_image_block_to_payload": extract_image_block_to_payload,
            "unique_element_ids": unique_element_ids,
            "starting_page_number": starting_page_number,
            "pdf_image_dpi": 300,
            # 根据语言设置OCR文本分组策略
            # "group_by_ocr_text": not is_chinese,  # 中文使用False，英文使用True
            # "group_by_ocr_text": False, # 这个似乎无法传递到build_layout_elements_from_ocr_regions，先手动将build_layout_elements_from_ocr_regions函数中的group_by_ocr_text设置为False，这个需要注意，后面需要完善，不确定是否影响英文效果
        }
        elements = partition(**partition_kwargs)  # type: ignore # pyright: ignore[reportGeneralTypeIssues]
        return _restore_pdf_layout_system(elements, pdf_reader, filename, strategy)
    except OSError as e:
        if (
            e.args
            and len(e.args) > 0
            and isinstance(e.args[0], str)
            and (
                "chipper-fast-fine-tuning is not a local folder" in e.args[0]
                or "ved-fine-tuning is not a local folder" in e.args[0]
            )
        ):
            print(e)
            raise HTTPException(
                status_code=400,
                detail=(
                    "The Chipper model is not available for download. It can be accessed via the official hosted API."
                ),
            ) from e

        # OSError isn't caught by our top level handler, so convert it here
        raise e
    except ValueError as e:
        if "Invalid file" in e.args[0]:
            raise HTTPException(status_code=400, detail=f"{file_content_type} not currently supported") from e
        if "Unstructured schema" in e.args[0]:
            raise HTTPException(
                status_code=400,
                detail="Json schema does not match the Unstructured schema",
            ) from e
        if "fast strategy is not available for image files" in e.args[0]:
            raise HTTPException(
                status_code=400,
                detail="The fast strategy is not available for image files",
            ) from e

        raise e
    except zipfile.BadZipFile:
        raise HTTPException(
            status_code=422,
            detail="File is not a valid docx",
        ) from None


def _check_pdf(file: IO[bytes]):
    """Check if the PDF file is encrypted, otherwise assume it is not a valid PDF."""
    try:
        pdf = PdfReader(file)

        # This will raise if the file is encrypted
        pdf.metadata  # noqa
        return pdf
    except FileNotDecryptedError:
        raise HTTPException(
            status_code=400,
            detail="File is encrypted. Please decrypt it with password.",
        ) from None
    except PdfReadError:
        raise HTTPException(status_code=422, detail="File does not appear to be a valid PDF") from None


def _validate_strategy(strategy: str) -> str:
    strategy = strategy.lower()
    strategies = ["fast", "hi_res", "auto", "ocr_only"]
    if strategy not in strategies:
        raise HTTPException(status_code=400, detail=f"Invalid strategy: {strategy}. Must be one of {strategies}")
    return strategy


def _validate_chunking_strategy(chunking_strategy: Optional[str]) -> Optional[str]:
    """Raise on `chunking_strategy` is not a valid chunking strategy name.

    Also provides case-insensitivity.
    """
    if chunking_strategy is None:
        return None

    chunking_strategy = chunking_strategy.lower()
    available_strategies = ["basic", "by_title"]

    if chunking_strategy not in available_strategies:
        raise HTTPException(
            status_code=400,
            detail=(f"Invalid chunking strategy: {chunking_strategy}. Must be one of {available_strategies}"),
        )

    return chunking_strategy


def get_validated_mimetype(filename: str) -> str | None:
    """The MIME-type of `file`.

    The mimetype is computed based on `file.content_type`, or the mimetypes lib if that's too
    generic. If the user has set UNSTRUCTURED_ALLOWED_MIMETYPES, validate against this list and
    return HTTP 400 for an invalid type.
    """
    # filename = str(file.filename)  # -- "None" when file.filename is None --
    content_type = mimetypes.guess_type(filename)[0]

    # Some filetypes missing for this library, just hardcode them for now
    if not content_type:
        if filename.endswith(".md"):
            content_type = "text/markdown"
        elif filename.endswith(".msg"):
            content_type = "message/rfc822"

    allowed_mimetypes_str = os.environ.get("UNSTRUCTURED_ALLOWED_MIMETYPES")
    if allowed_mimetypes_str is not None:
        allowed_mimetypes = allowed_mimetypes_str.split(",")

        if content_type and content_type not in allowed_mimetypes:
            raise HTTPException(
                status_code=400,
                detail=(f"File type {content_type} is not supported."),
            )

    return content_type

def _possibly_scan_image_page(images, page_width, page_height):
    for image in images:
        height, width = image.get("height", 0), image.get("width", 0)
        if height > page_height * SCAN_THRESHOLD and width > page_width * SCAN_THRESHOLD:
            return True

    return False

def is_scanned_pdf(path: str) -> bool:
    """
    Determines whether a given PDF file is likely to be a scanned (image-based) document.

    This function analyzes the first few pages of a PDF to detect whether the content is
    primarily composed of large embedded images, which is characteristic of scanned documents.
    It also checks for minimal textual content as a secondary heuristic. If a significant
    portion of the analyzed pages meet these criteria, the document is considered scanned.

    A page is considered likely to be scanned if:
    - It contains images that are large relative to the page dimensions, or
    - It contains very little selectable text (below a defined character threshold).

    Parameters:
        path (str): The file path to the PDF document to be analyzed.

    Returns:
        bool: True if the PDF appears to be a scanned document (image-based),
              False if it is likely to be a digitally generated PDF with searchable text.
    Notes:
        - The function only analyzes the first few pages (as defined by `SCAN_CHECK_PAGES`).
    """
    try:
        likely_scan_pages = 0
        checked_page = 0
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages[:SCAN_CHECK_PAGES]:
                checked_page += 1
                if page.images:
                    if _possibly_scan_image_page(page.images, page.width, page.height):
                        likely_scan_pages += 1
                    else:
                        text = remove_docu_sign(page.extract_text().strip())
                        if len(text) < NATIVE_PDF_TEXT_LIMIT:
                            likely_scan_pages += 1
        if likely_scan_pages >= checked_page * SCAN_THRESHOLD:
            return True
        return False
    except Exception:
        return False

def general_partition(
    filename: str,
    file_content_type: str | None,
    **partition_params,
):
    chunking_strategy = _validate_chunking_strategy(partition_params.pop("chunking_strategy", None))

    file_type = file_content_type or get_validated_mimetype(filename)

    if file_type == "application/pdf" and is_scanned_pdf(filename):
        partition_params["strategy"] = "ocr_only"
    with open(filename, "rb") as _file:
        encoding = detect(_file.read())["encoding"]
        # encoding = "utf-8"
        print(f"encoding: {encoding}")
        _file.seek(0)
        response = pipeline_api(
            _file,
            filename=filename,
            file_content_type=file_type,
            chunking_strategy=chunking_strategy,
            encoding=encoding,
            **partition_params,
        )
        return response




def _filter_metadata(metadata: dict) -> dict:
    return {k: v for k, v in metadata.items() if k in METADATA_KEYS}

def remove_docu_sign(text: str) -> str:
    return re.sub(IGNORE_DOCU_SIGN_REGEX, "", text)

def postprocess_chunks(chunks: list[dict]) -> list[dict]:
    res = []
    for chunk in chunks:
        if not chunk["text"].strip():
            continue
        try:
            metadata = chunk.get("metadata", {})
            chunk["metadata"] = _filter_metadata(metadata)
            if "orig_elements" in metadata:
                orig_elements = elements_from_base64_gzipped_json(metadata["orig_elements"])
                chunk["metadata"]["orig_elements"] = [
                    _filter_metadata(element.metadata.to_dict()) for element in orig_elements
                ]
        except Exception as e:
            print("failed to parse metadata", e)
        chunk["text"] = remove_docu_sign(chunk["text"])
        res.append(chunk)
    return res



def partition_and_chunk(
    filename: str,
    file_content_type: str | None,
    partition_kwargs: dict,
    chunk_kwargs: dict,
):
    elements = general_partition(
        filename,
        file_content_type=file_content_type,
        **partition_kwargs,
    )
    chunked_elements = chunk_elements(elements, **chunk_kwargs)
    # chunk_context = get_context_for_chunk(elements, chunked_elements, organization_id)
    chunk_context = {}
    chunked_elements_dicts = elements_to_dicts(chunked_elements)

    # update chunk_with_context to res
    for item in chunked_elements_dicts:
        item.update({"chunk_context": chunk_context.get(item["element_id"], "")})

    res = postprocess_chunks(chunked_elements_dicts)

    # if filename and os.path.exists(filename):
    #     try:
    #         os.remove(filename)
    #     except Exception as e:
    #         print(f"Failed to clean up file {filename}: {e}")

    return res


def unstructured_handler(event):
    file_path = event.get("file_path")
    print(f'file_path: {file_path}')

    partition_kwargs = event.get("partition_kwargs")
    chunk_kwargs = event.get("chunk_kwargs")
    filename, file_content_type = file_path, "application/pdf"
    # filename, file_content_type = "/Users/xinyizhang/Downloads/TELEGLOBEINTERNATIONALHOLDINGSLTD_03_29_2004-EX-10.10-CONSTRUCTION_AND_MAINTENANCE_AGREEMENT.pdf", "application/pdf"
    try:
        return partition_and_chunk(
            filename, file_content_type, partition_kwargs, chunk_kwargs
        )
    finally:
        if os.path.exists(filename):
            pass
            # os.remove(filename)


def setup_milvus_collection(collection_name: str):
    """
    Setup Milvus collection for storing document chunks
    """

    if not collection_name:
        raise ValueError("Collection name is required")

    try:
        milvus_uri = os.environ.get('MILVUS_URI')
        token = os.environ.get('MILVUS_TOKEN')
        milvus_client = MilvusClient(uri=milvus_uri, token=token)
        print(f"Connected to Milvus: {milvus_uri}")
        
        if milvus_client.has_collection(collection_name):
            print(f"Collection {collection_name} already exists, skipping creation")
            return milvus_client
        
        print(f"Creating collection: {collection_name}")
        schema = milvus_client.create_schema()
        schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field("knowledge_file_id", DataType.VARCHAR, max_length=500)
        schema.add_field("knowledge_base_id", DataType.VARCHAR, max_length=500)
        schema.add_field("name", DataType.VARCHAR, max_length=500)
        schema.add_field("text", DataType.VARCHAR, max_length=10000)
        schema.add_field("uploaded_user_id", DataType.VARCHAR, max_length=10000)
        schema.add_field("type", DataType.VARCHAR, max_length=500)
        schema.add_field("size", DataType.INT64)
        schema.add_field("orig_elements", DataType.VARCHAR, max_length=20000)
        schema.add_field("text_embedding", DataType.FLOAT_VECTOR, dim=1536)
        
        index_params = milvus_client.prepare_index_params()
        index_params.add_index("text_embedding", metric_type="COSINE")
        
        milvus_client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params
        )
        print(f"Collection {collection_name} created successfully")
        return milvus_client
    except Exception as e:
        print(f"Error setting up Milvus collection: {e}")
        return None


def store_chunks_to_milvus(chunks: list[dict], file_info: dict, milvus_client: MilvusClient, collection_name: str):
    """
    Store document chunks to Milvus with embeddings (using batch processing)
    """
    try:
        # First, collect all valid texts and metadata
        valid_chunks = []
        texts_for_embedding = []
        
        file_name = file_info.get("name")
        knowledge_file_id = file_info.get("id")
        knowledge_base_id = file_info.get("knowledge_base_id")
        size = file_info.get("size")
        uploaded_user_id = file_info.get("uploaded_user_id")
        file_type = file_info.get("type")
        
        for chunk in chunks:
            text = chunk.get("text", "")
            if not text.strip():
                continue
            
            # Extract orig_elements from metadata
            orig_elements = chunk.get("metadata", {}).get("orig_elements", [])
            orig_elements_str = json.dumps(orig_elements, ensure_ascii=False)
            
            valid_chunks.append({
                "text": text[:10000],  # Truncate if too long
                "orig_elements_str": orig_elements_str[:20000],  # Truncate if too long
            })
            texts_for_embedding.append(text[:10000])
        
        if not valid_chunks:
            print(f"No valid chunks to insert from {file_name}")
            return 0
        
        # Generate embeddings for all texts in batch
        print(f"Generating embeddings for {len(texts_for_embedding)} chunks from {file_name}...")
        embeddings = get_openai_embeddings_batch(texts_for_embedding)
        
        if len(embeddings) != len(valid_chunks):
            print(f"Embedding count mismatch: expected {len(valid_chunks)}, got {len(embeddings)}")
            return 0
        
        # Prepare data for insertion
        data_to_insert = []
        for chunk_data, embedding in zip(valid_chunks, embeddings):
            data_to_insert.append({
                "name": file_name,
                "type": file_type,
                "size": size,
                "uploaded_user_id": uploaded_user_id,
                "knowledge_file_id": knowledge_file_id,
                "knowledge_base_id": knowledge_base_id,
                "text": chunk_data["text"],
                "orig_elements": chunk_data["orig_elements_str"],
                "text_embedding": embedding
            })
        
        # Insert data
        result = milvus_client.insert(collection_name, data_to_insert)
        print(f"Inserted {len(data_to_insert)} chunks from {file_name}")
        return len(data_to_insert)
            
    except Exception as e:
        print(f"Error storing chunks to Milvus: {e}")
        return 0


def test_milvus_search(milvus_client: MilvusClient, collection_name: str):
    """
    Test Milvus search functionality with sample queries
    """
    try:
        test_queries = [
            "什么时候签订下一年度车辆维修合同",
        ]
        
        print("\n=== Testing Milvus Search ===")
        
        # Generate embeddings for all queries in batch
        print("Generating embeddings for test queries...")
        query_embeddings = get_openai_embeddings_batch(test_queries)
        
        if len(query_embeddings) != len(test_queries):
            print(f"Failed to generate embeddings for all queries: expected {len(test_queries)}, got {len(query_embeddings)}")
            return
        
        for i, (query, query_embedding) in enumerate(zip(test_queries, query_embeddings), 1):
            print(f"\nTest Query {i}: {query}")
            
            if not query_embedding:
                print("Failed to generate query embedding")
                continue
            
            # Search
            search_params = {"metric_type": "COSINE", "params": {"level": 2}}
            results = milvus_client.search(
                collection_name=collection_name,
                data=[query_embedding],
                limit=3,
                search_params=search_params,
                anns_field="text_embedding",
                output_fields=["file_name", "text"]
            )
            
            print(f"Found {len(results[0])} results:")
            for j, result in enumerate(results[0]):
                print(f"  {j+1}. File: {result['entity']['file_name']}")
                print(f"     Score: {result['distance']:.4f}")
                print(f"     Text: {result['entity']['text']}...")
                print()
    except Exception as e:
        print(f"Error testing Milvus search: {e}")

if __name__ == "__main__":
    # Setup Milvus collection
    collection_name = "bjtv"
    milvus_client = setup_milvus_collection(collection_name=collection_name)
    if not milvus_client:
        print("Failed to setup Milvus collection, exiting...")
        exit(1)

    # Test search functionality
    # test_milvus_search(milvus_client, collection_name)
    # exit(0)
    
    dir = "/Users/xinyizhang/Downloads/bjtv"
    total_chunks_stored = 0
    
    for file in os.listdir(dir):
        if not file.endswith(".pdf"):
            continue
        
        file_path = os.path.join(dir, file)
        print(f'\n=== Processing file: {file} ===')
        
        # Parse document using unstructured
        result: list[dict] = unstructured_handler(
            {
                "file_path": file_path,
                "chunk_kwargs": {
                    "max_characters": 1000,
                    "overlap": 0,
                    "include_orig_elements": True,
                },
                "partition_kwargs": {
                    "strategy": "hi_res",
                    # "strategy": "auto",
                    # "strategy": "ocr_only",
                    "extract_table": True,
                    "languages": ["chi_sim"],  # unstructured的语言检测
                    "ocr_languages": ["chi_sim"],  # 使用 "en" 而不是 "eng" 以适配 PaddleOCR
                    "pdf_image_dpi": 300,
                },
            }
        )
        
        print(f'Parsed {len(result)} chunks from {file}')
        for idx, item in enumerate(result):
            print(f'Chunk {idx+1}: item: {item}')
        continue
        
        # Store chunks to Milvus
        chunks_stored = store_chunks_to_milvus(result, file, milvus_client, collection_name)
        total_chunks_stored += chunks_stored
        
        # Print first few chunks for debugging
        print(f'Sample chunks from {file}:')
        for i, item in enumerate(result[:2]):  # Show only first 2 chunks
            print(f'Chunk {i+1}: {item["text"][:200]}...')
    
    print(f'\n=== Summary ===')
    print(f'Total chunks stored in Milvus: {total_chunks_stored}')
    
    # Flush collection to ensure data is persisted
    if total_chunks_stored > 0:
        milvus_client.flush(collection_name)
        print('Data flushed to Milvus')
