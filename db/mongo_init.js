// 使用 mongo shell 或 mongosh 运行
// 创建集合与索引
db = db.getSiblingDB('mtikguard');

db.createCollection('video_meta');
db.createCollection('features_temp');

db.video_meta.createIndex({ "videoId": 1, "uploadTime": -1 });
db.features_temp.createIndex({ "videoId": 1, "createdAt": -1 });