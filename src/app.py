# -*- coding: utf-8 -*-
"""Flask 后端：首页、图片推理、健康检查、模型信息。

启动：python src/app.py  （默认 http://127.0.0.1:5000）
生产环境用 gunicorn/waitress，不建议直接跑 Flask 开发服务器。
"""
import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from config import (FRONTEND_DIR, UPLOAD_DIR, CLASSES, MODEL_CONFIG,
                    BEST_MODEL, ensure_dirs)
from predict import Predictor

ensure_dirs()
app = Flask(__name__, template_folder=str(FRONTEND_DIR), static_folder=str(FRONTEND_DIR))
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024     # 单文件上限 10MB
ALLOWED_EXT = {"jpg", "jpeg", "png", "webp", "bmp"}

# 模型在启动时加载一次并常驻内存，加载失败则服务不启动
try:
    predictor = Predictor()
    print(f"[启动] 模型加载成功: {predictor.meta.get('model_name')}")
except Exception as e:
    raise RuntimeError(f"模型加载失败，服务拒绝启动：{e}")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def is_real_image(path):
    """按文件头校验真实格式，防止改扩展名的攻击文件。"""
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": True})


@app.route("/model-info")
def model_info():
    return jsonify({
        "model": predictor.meta.get("model_name"),
        "version": predictor.meta.get("experiment", "v1"),
        "classes": CLASSES,
        "num_classes": len(CLASSES),
        "input_size": predictor.size,
        "device": str(predictor.device),
        "status": "loaded",
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "未选择文件"}), 400
    f = request.files["file"]
    if not f or f.filename == "":
        return jsonify({"error": "文件名为空"}), 400
    if not allowed_file(f.filename):
        return jsonify({"error": "不支持的文件类型，仅允许 JPG/PNG/WEBP/BMP"}), 400

    # 随机化文件名，避免路径穿越；不采用用户原始文件名
    ext = f.filename.rsplit(".", 1)[1].lower()
    tmp = UPLOAD_DIR / f"{uuid.uuid4().hex}.{ext}"
    try:
        f.save(tmp)
        if tmp.stat().st_size == 0:
            return jsonify({"error": "空文件"}), 400
        if not is_real_image(tmp):
            return jsonify({"error": "文件内容不是有效图片"}), 400
        result = predictor.predict(tmp)
        return jsonify(result)
    except Exception as e:
        app.logger.exception("推理失败")
        return jsonify({"error": f"推理失败: {e}"}), 500
    finally:
        if tmp.exists():
            tmp.unlink()          # 上传后及时清理，保护隐私


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=False)
