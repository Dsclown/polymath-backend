import os
import tempfile
import requests
import json
import oss2
from sqlalchemy import create_engine, text
from sanic import request
from sanic import response
from sanic import response as sanic_response
from unstructured_handler import unstructured_handler, setup_milvus_collection, store_chunks_to_milvus

# 添加新的环境变量配置
MOONSHOT_API_KEY = os.getenv("MOONSHOT_API_KEY_LETU")
MOONSHOT_API_BASE_URL = os.getenv("MOONSHOT_API_BASE_URL", "https://api.moonshot.cn/v1")
DEEPSEEK_API_KEY = os.getenv("OPENAI_API_KEY_DEEPSEEK_LETU")
DEEPSEEK_API_BASE_URL = os.getenv(
    "OPENAI_API_BASE_URL_DEEPSEEK", "https://api.deepseek.com/v1"
)

# OSS配置
ALI_OSS_ACCESS_KEY = os.getenv("ALI_OSS_ACCESS_KEY")
ALI_OSS_ACCESS_SECRET = os.getenv("ALI_OSS_ACCESS_SECRET")
ALI_OSS_ENDPOINT = os.getenv("ALI_OSS_ENDPOINT")
ALI_OSS_BUCKET = os.getenv("ALI_OSS_BUCKET")
ALI_OSS_REGION = os.getenv("ALI_OSS_REGION")

# 数据库配置
DATABASE_URL = os.getenv("DATABASE_URL")
engine = create_engine(DATABASE_URL)


def download_file_from_oss(file_id: str, file_type: str) -> str:
    """
    从OSS下载文件到本地临时目录
    """
    try:        
        # 创建OSS客户端
        auth = oss2.Auth(ALI_OSS_ACCESS_KEY, ALI_OSS_ACCESS_SECRET)
        bucket = oss2.Bucket(auth, ALI_OSS_ENDPOINT, ALI_OSS_BUCKET)
        
        # 根据文件类型确定OSS路径
        folder_path = 'knowledge'  # 默认使用knowledge文件夹
        oss_path = f"{folder_path}/{file_id}"
        
        # 创建临时文件
        temp_file_path = tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file_type.split("/")[-1]}').name
        
        # 下载文件
        bucket.get_object_to_file(oss_path, temp_file_path)
        
        print(f'Downloaded file from OSS successfully: {oss_path} to {temp_file_path}')
        return temp_file_path
    except Exception as e:
        print(f'Failed to download file from OSS: {e}')
        raise e

def process_pdf_content(file_info: dict, file_path: str, collection_name: str, file_name: str = "unknown") -> dict:
    """
    核心PDF处理逻辑，被其他函数调用
    """
    try:
        # 设置Milvus集合
        if '-' in collection_name:
            original_collection_name = collection_name
            collection_name = collection_name.replace('-', '_')
            print(f'will rewrite collection_name from {original_collection_name} to {collection_name}')
        print(f'collection_name: {collection_name}')
        
        milvus_client = setup_milvus_collection(collection_name=collection_name)
        if not milvus_client:
            raise Exception("Failed to setup Milvus collection")
        
        # 处理PDF文件
        result = unstructured_handler({
            "file_path": file_path,
            "chunk_kwargs": {
                "max_characters": 1000,
                "overlap": 0,
                "include_orig_elements": True,
            },
            "partition_kwargs": {
                "strategy": "hi_res",
                "extract_table": True,
                "languages": ["chi_sim"],
                "ocr_languages": ["chi_sim"],
                "pdf_image_dpi": 300,
            },
        })
        
        # 存储chunks到Milvus
        chunks_stored = store_chunks_to_milvus(
            result, file_info, milvus_client, collection_name)
        
        return {
            "success": True,
            "chunks_processed": len(result),
            "chunks_stored": chunks_stored,
            "file_name": file_name
        }
        
    except Exception as e:
        print(f'Error processing PDF content: {e}')
        return {
            "success": False,
            "error": str(e),
            "file_name": file_name
        }

def update_knowledge_file_status(file_id: str, status: str):
    """
    更新knowledge base表中的文件状态
    """
    try:
        with engine.connect() as connection:
            with connection.begin():
                connection.execute(text("UPDATE \"KnowledgeFile\" SET process_status = :status WHERE id = :file_id"), {"status": status, "file_id": file_id})
    except Exception as e:
        print(f'Failed to update knowledge file status: {e}')
        raise e

async def process_files_batch(request):
    """
    批量处理文件，从OSS下载文件后进行处理
    """
    try:
        # 获取请求参数
        data = request.json
        file_ids = data.get("file_ids", [])
        collection_name = data.get("collection_name", "bjtv")
        
        if not file_ids:
            return sanic_response.json({"error": "No file_ids provided"}, status=400)
        
        print(f'Processing batch files: {file_ids}, collection: {collection_name}')
        
        results = []
        temp_files = []
        
        for file_id in file_ids:
            try:

                with engine.connect() as connection:
                    with connection.begin():
                        file_info = connection.execute(text("SELECT * FROM \"KnowledgeFile\" WHERE id = :file_id"), {"file_id": file_id}).fetchone()
                        print(f'file_info from db: {file_info}')
                        file_info = file_info._asdict()
                
                if not file_info:
                    print(f'[ERROR] File not found in database: {file_id}')
                    results.append({
                        "file_id": file_id,
                        "success": False,
                        "error": "File not found in database"
                    })
                    continue
                
                # 检查文件类型
                # if not file_info["type"].lower().endswith('.pdf'):
                #     print(f'[ERROR] File type not supported: {file_info["type"]}')
                #     results.append({
                #         "file_id": file_id,
                #         "success": False,
                #         "error": "Only PDF files are supported"
                #     })
                #     continue
                
                # 更新状态为处理中
                update_knowledge_file_status(file_id, "PENDING")
                
                # 从OSS下载文件
                temp_file_path = download_file_from_oss(file_id, file_info["type"])
                temp_files.append(temp_file_path)
                
                # 处理PDF文件
                result = process_pdf_content(file_info, temp_file_path, collection_name, file_info["name"])
                
                if result["success"]:
                    # 更新状态为已处理
                    update_knowledge_file_status(file_id, "PROCESSED")
                    results.append({
                        "file_id": file_id,
                        "success": True,
                        "chunks_processed": result["chunks_processed"],
                        "chunks_stored": result["chunks_stored"],
                        "file_name": result["file_name"]
                    })
                else:
                    # 更新状态为错误
                    update_knowledge_file_status(file_id, "ERROR")
                    results.append({
                        "file_id": file_id,
                        "success": False,
                        "error": result["error"]
                    })
            except Exception as e:
                print(f'Error processing file {file_id}: {e}')
                # 更新状态为错误
                try:
                    update_knowledge_file_status(file_id, "ERROR")
                except:
                    pass
                results.append({
                    "file_id": file_id,
                    "success": False,
                    "error": str(e)
                })
        
        # 清理临时文件
        for temp_file in temp_files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
                    print(f'Cleaned up temp file: {temp_file}')
            except Exception as e:
                print(f'Failed to clean up temp file {temp_file}: {e}')
        
        # 统计结果
        success_count = len([r for r in results if r["success"]])
        error_count = len([r for r in results if not r["success"]])
        
        return sanic_response.json({
            "message": f"Batch processing completed. {success_count} successful, {error_count} failed.",
            "total_files": len(file_ids),
            "successful_files": success_count,
            "failed_files": error_count,
            "results": results
        })
        
    except Exception as e:
        return sanic_response.json({"error": str(e)}, status=500)

