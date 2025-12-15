# coding: utf-8

import argparse
import os
import sys
import uuid

from sanic import Sanic
from sanic import response as sanic_response
from sanic.worker.manager import WorkerManager

current_script_path = os.path.abspath(__file__)  # 获取当前脚本的绝对路径
current_dir = os.path.dirname(
    current_script_path
)  # 获取当前脚本的父目录的路径，即`qanything_server`目录
parent_dir = os.path.dirname(
    current_dir
)  # 获取`qanything_server`目录的父目录，即`qanything_kernel`
root_dir = os.path.dirname(parent_dir)  # 获取根目录：`qanything_kernel`的父目录
sys.path.append(root_dir)  # 将项目根目录添加到sys.path

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
sys.path.append(root_dir)

from handler import *

WorkerManager.THRESHOLD = 6000

parser = argparse.ArgumentParser()
parser.add_argument(
    "--host", dest="host", default="0.0.0.0", help="set host for server"
)
parser.add_argument(
    "--port", dest="port", default=8888, type=int, help="set port for server"
)
parser.add_argument(
    "--workers", dest="workers", default=3, type=int, help="sanic server workers number"
)
args = parser.parse_args()

app = Sanic("server")
app.config.REQUEST_MAX_SIZE = 100 * 1024 * 1024  # 设置请求体最大为 100MB
app.config.REQUEST_TIMEOUT = 300  # 设置请求超时为5分钟
app.config.RESPONSE_TIMEOUT = 300  # 设置响应超时为5分钟
app.static("/static", "./static")  # 将 /static 路径映射到 static 文件夹


# CORS中间件，用于在每个响应中添加必要的头信息
@app.middleware("response")
async def add_cors_headers(request, response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Credentials"] = "true"


@app.middleware("request")
async def handle_options_request(request):
    if request.method == "OPTIONS":
        headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
            "Access-Control-Allow-Credentials": "true",  # 如果需要的话
        }
        return sanic_response.text("", headers=headers)


@app.middleware("request")
async def generate_log_id(request):
    log_id = str(uuid.uuid4())  # 生成唯一的 logid
    # 将 logid 保存在请求对象的 ctx 属性中
    # ctx 是 Sanic 提供的请求上下文对象
    request.ctx.log_id = log_id



app.add_route(process_files_batch, "/api/process_files_batch", methods=["POST"])

if __name__ == "__main__":
    app.run(host=args.host, port=args.port, workers=args.workers, access_log=False)
