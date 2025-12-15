from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Optional

import numpy as np
from unstructured_inference.constants import Source
from unstructured_inference.inference.elements import TextRegion, TextRegions
from unstructured_inference.inference.layoutelement import (
    LayoutElement,
    LayoutElements,
    partition_groups_from_regions,
)

from unstructured.documents.elements import ElementType

if TYPE_CHECKING:
    from unstructured_inference.inference.elements import Rectangle


def build_text_region_from_coords(
    x1: int | float,
    y1: int | float,
    x2: int | float,
    y2: int | float,
    text: Optional[str] = None,
    source: Optional[Source] = None,
) -> TextRegion:
    """"""
    return TextRegion.from_coords(x1, y1, x2, y2, text=text, source=source)


def build_layout_element(
    bbox: "Rectangle",
    text: Optional[str] = None,
    source: Optional[Source] = None,
    element_type: Optional[str] = None,
) -> LayoutElement:
    """"""

    return LayoutElement(bbox=bbox, text=text, source=source, type=element_type)


def build_layout_elements_from_ocr_regions(
    ocr_regions: TextRegions,
    ocr_text: Optional[str] = None,
    group_by_ocr_text: bool = False,
) -> LayoutElements:
    """
    Get layout elements from OCR regions
    """
    for ocr_region in ocr_regions.as_list():
        print(f'text_region.text: {ocr_region.text}, text_region.bbox: {ocr_region.bbox}, source: {ocr_region.source}, file: {inspect.currentframe().f_code.co_filename}, function: {inspect.currentframe().f_code.co_name}, line: {inspect.currentframe().f_lineno}')
    group_by_ocr_text = False # 吴少云20250608 测试用，先强制不使用文本匹配分组，避免中文情况下导致的内容丢失

    grouped_regions = []
    if group_by_ocr_text:
        text_sections = ocr_text.split("\n\n")
        mask = np.ones(ocr_regions.texts.shape).astype(bool)
        indices = np.arange(len(mask))
        for text_section in text_sections:
            regions = []
            words = text_section.replace("\n", " ").split()
            print(f'words: {words}, file: {inspect.currentframe().f_code.co_filename}, function: {inspect.currentframe().f_code.co_name}, line: {inspect.currentframe().f_lineno}')
            for i, text in enumerate(ocr_regions.texts[mask]):
                if not words:
                    break
                if text in words:
                    regions.append(indices[mask][i])
                    words.remove(text)

            if not regions:
                continue

            mask[regions] = False
            grouped_regions.append(ocr_regions.slice(regions))
    else:
        grouped_regions = partition_groups_from_regions(ocr_regions)

    # 添加调试信息查看分组情况
    print(f'Total groups: {len(grouped_regions)}, file: {inspect.currentframe().f_code.co_filename}, function: {inspect.currentframe().f_code.co_name}, line: {inspect.currentframe().f_lineno}')
    for i, group in enumerate(grouped_regions):
        print(f'Group {i}: {[text for text in group.texts]}, file: {inspect.currentframe().f_code.co_filename}, function: {inspect.currentframe().f_code.co_name}, line: {inspect.currentframe().f_lineno}')

    merged_regions = TextRegions.from_list([merge_text_regions(group) for group in grouped_regions])
    print(f'merged_regions.texts: {merged_regions.texts}, file: {inspect.currentframe().f_code.co_filename}, function: {inspect.currentframe().f_code.co_name}, line: {inspect.currentframe().f_lineno}')
    return LayoutElements(
        element_coords=merged_regions.element_coords,
        texts=merged_regions.texts,
        sources=merged_regions.sources,
        element_class_ids=np.zeros(merged_regions.texts.shape),
        element_class_id_map={0: ElementType.UNCATEGORIZED_TEXT},
    )


def merge_text_regions(regions: TextRegions) -> TextRegion:
    """
    Merge a list of TextRegion objects into a single TextRegion.

    Parameters:
    - group (TextRegions): A group of TextRegion objects to be merged.

    Returns:
    - TextRegion: A single merged TextRegion object.
    """

    if not regions:
        raise ValueError("The text regions to be merged must be provided.")

    min_x1 = regions.x1.min().astype(float)
    min_y1 = regions.y1.min().astype(float)
    max_x2 = regions.x2.max().astype(float)
    max_y2 = regions.y2.max().astype(float)

    # 调试信息：查看合并前的文本
    valid_texts = [text for text in regions.texts if text]
    print(f'merge_text_regions input texts: {valid_texts}, file: {inspect.currentframe().f_code.co_filename}, function: {inspect.currentframe().f_code.co_name}, line: {inspect.currentframe().f_lineno}')
    
    # 修改合并逻辑：对于中文，不添加空格；对于英文，保留空格
    merged_text_parts = []
    for text in valid_texts:
        if text:
            # 检查是否为中文字符（简单的中文字符检测）
            if any('\u4e00' <= char <= '\u9fff' for char in text):
                # 中文字符，不添加空格
                if merged_text_parts and not merged_text_parts[-1].endswith(' '):
                    merged_text_parts.append(text)
                else:
                    merged_text_parts.append(text)
            else:
                # 非中文字符，添加空格
                merged_text_parts.append(text)
    
    # 智能连接：相邻的中文字符不加空格，其他情况加空格
    merged_text = ""
    for i, text in enumerate(merged_text_parts):
        if i == 0:
            merged_text = text
        else:
            prev_text = merged_text_parts[i-1]
            # 如果前一个和当前都是中文，不加空格
            # if (any('\u4e00' <= char <= '\u9fff' for char in prev_text) and 
            #     any('\u4e00' <= char <= '\u9fff' for char in text)):
            #     merged_text += text
            # else:
            #     merged_text += " " + text
            merged_text += text
    
    print(f'merge_text_regions output text: {merged_text}, file: {inspect.currentframe().f_code.co_filename}, function: {inspect.currentframe().f_code.co_name}, line: {inspect.currentframe().f_lineno}')
    
    # assumption is the regions has the same source
    source = regions.sources[0]

    return TextRegion.from_coords(min_x1, min_y1, max_x2, max_y2, merged_text, source)
