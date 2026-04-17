from flask_sqlalchemy import SQLAlchemy
from flask_jwt_extended import JWTManager
from pymongo import MongoClient
from urllib.parse import urlparse


db = SQLAlchemy()
jwt = JWTManager()


def init_mongo(app):
    """
    使用 pymongo 初始化 MongoClient，并挂载到 app 对象：
    - app.mongo_client: MongoClient 实例
    - app.mongo_db: 默认数据库实例（来源于 URI path，若空则使用 'mtikguard'）
    """
    mongo_uri = app.config.get("MONGO_URI")
    client = MongoClient(mongo_uri)
    parsed = urlparse(mongo_uri)
    db_name = parsed.path.strip("/") if parsed.path.strip("/") else "mtikguard"
    app.mongo_client = client
    app.mongo_db = client[db_name]