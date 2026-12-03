# 鑫茂出库视觉核对工作台（xinmao-outbound）

一个**无业务数据库、照片随用随弃、Docker 单容器一键部署**的仓库出库视觉核对工作台。上传「现场拍摄的商品下单图」与「仓管订货出库单」，自动拆图识别手写货号与箱数、只读比对商品向量索引库 Top 3（同步覆盖停用款兜底），一屏完成货号绑定与数量差异核对，一键导出可导入库存系统的 `confirmed.csv` 与高清 PNG 拣货对照图。

---

## 核心特性

- **双单据自动解析对齐**：自动切分一图多货现场照片（混色同款合并为整体框）、提取手写临时货号与箱数×装箱数，并结合仓管送货单实际出库箱规与完/欠备注自动对齐。
- **只读向量检索 + 停用兜底**：以 SQLite 只读模式挂载商品向量索引（`qwen3-vl-embedding`），单次向量同时比对「启用库 Top 3」与「停用库兜底」，自动匹配装箱数与备注消歧，低置信款防盲选提示。
- **单页双视图工作台**：`核对工作台`（支持鼠标拉框重裁单条重搜、货号即时查库、一键采纳高置信推荐）与 `导出结果`（高清 PNG 预览 + `confirmed.csv` 下载）清晰分离。
- **页面内热切换模型**：点击顶栏模型按钮即可切换视觉识别模型（如 `qwen3-vl-plus`、`qwen3.8-max`、OpenAI 兼容接口或 Gemini 视觉模型）及自定义 API Key（仅存内存，不落盘）。
- **无库零负担部署**：只读挂载外部向量索引与展示图（替换 `.sqlite` 后自动热重载），任务目录按 TTL 自动清理。

---

## 目录结构

```text
xinmao-outbound/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI 入口、口令门禁、文件与 API 路由
│   │   ├── outbound_service.py  # 无库任务编排、单条重裁、TTL 清理与双导出
│   │   ├── vision_parser.py     # 视觉大模型解析现场下单图与送货单、EXIF 裁剪
│   │   ├── vector_index.py      # 只读 SQLite 向量矩阵检索与热重载缓存
│   │   ├── embed_client.py      # 图像预处理与 qwen3-vl-embedding 客户端
│   │   ├── picking_sheet.py     # 离线高清 PNG 拣货对照图渲染与数量比对
│   │   ├── credentials.py       # 环境变量 API Key 读取与校验
│   │   └── config.py            # 模型与挂载路径配置
│   ├── tests/
│   │   └── test_outbound.py     # 离线单元测试与 FastAPI 接口测试
│   └── requirements.txt
├── frontend/
│   └── index.html               # 原生 HTML/JS 单页工作台（零前端构建）
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 快速启动（Docker Compose）

### 1. 准备只读数据目录

无论是本地电脑还是云服务器，宿主机数据目录（`XINMAO_DATA_HOST_DIR`）只需包含以下两个子目录：

```text
<XINMAO_DATA_HOST_DIR>/
├── 01_商品图片/
│   └── 展示图片/
│       └── products/...
└── 03_向量索引/
    └── xinmao_product_vectors_v1.sqlite
```

### 2. 配置环境变量并启动

```bash
cp .env.example .env
# 编辑 .env，填写 DASHSCOPE_API_KEY、APP_ACCESS_KEY、XINMAO_DATA_HOST_DIR、APP_PORT
docker compose up -d --build
```

浏览器打开 `http://127.0.0.1:8000`（或你在 `.env` 中设置的 `APP_PORT`）即可使用。

### 3. 更新向量库（热重载）

将新版 `xinmao_product_vectors_v1.sqlite` 原子替换到宿主机 `03_向量索引/` 并同步新增展示图后，容器会在下一次请求时自动检测文件修改时间并重载向量矩阵，无需重启。
