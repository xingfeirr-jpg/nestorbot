# xMemory Web Visualization

一个基于思维导图风格的 xMemory 知识图谱可视化前端，连接 Neo4j 图数据库。

## 功能特性

- 🌳 **三层级思维导图视图**: Theme (主题) → Semantic (语义单元) → Episode (对话片段)
- 🔍 **关键词搜索**: 快速定位任意节点
- 📊 **实时统计**: 显示主题、语义单元、片段数量
- 📝 **详情查看**: 点击节点查看完整内容
- 💬 **原始对话**: 查看每个片段的原始对话消息
- 🔄 **交互操作**: 拖拽节点、缩放、过滤

## 快速开始

### 1. 确保依赖已安装

```bash
pip install -r nestorbot/web/requirements.txt
```

### 2. 确保 Neo4j 服务运行

```bash
# 使用 Docker
docker run -d --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password \
  neo4j:latest
```

### 3. 设置环境变量

创建或编辑 `.env` 文件：

```env
NEO4J_PSWD=your_neo4j_password
```

### 4. 启动 Web 服务

```bash
cd nestorbot
python -m nestorbot.web.app
```

或直接运行：

```bash
python nestorbot/web/app.py
```

### 5. 打开浏览器

访问 http://localhost:5000

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 主页面 |
| `/api/graph` | GET | 获取完整图谱数据 |
| `/api/episode/<id>` | GET | 获取片段原始消息 |
| `/api/semantic/<id>` | GET | 获取语义单元详情 |
| `/api/search?q=<keyword>` | GET | 搜索节点 |

## 图谱结构

```
Theme (主题)
    │
    ├── Semantic (语义单元)
    │       │
    │       └── Episode (对话片段)
    │               ├── [user] 原始消息
    │               └── [assistant] 原始消息
    │
    ├── Semantic (语义单元)
    │       │
    │       └── Episode (对话片段)
    ...
```

## 节点类型

| 类型 | 颜色 | 说明 |
|------|------|------|
| Theme | 青色 (#00d9ff) | 顶层主题 |
| Semantic | 绿色 (#00ff88) | 语义单元/事实 |
| Episode | 红色 (#ff6b6b) | 对话片段 |

## 快捷操作

- **拖拽**: 拖动节点调整位置
- **滚轮**: 缩放视图
- **双击背景**: 重置视图
- **搜索框**: 快速定位节点
