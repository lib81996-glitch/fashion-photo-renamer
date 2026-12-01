# 白底服装图智能重命名

用本地图像特征把白底服装图初步分为上半身、下半身、全身，再按商品文件夹批量命名。适合作为商品图裁剪前的整理步骤。

| 类型 | 前缀 | 示例 |
| --- | --- | --- |
| 上半身 | SY | SY-商品A-01.jpg |
| 下半身 | KZ | KZ-商品A-01.jpg |
| 全身 | QS | QS-商品A-01.jpg |

## 安装运行

Windows 推荐 Python 3.12，安装时保留 Tcl/Tk。在项目目录打开 PowerShell。

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

1. 双击 `run.bat`，选择商品图的根目录。工具会递归扫描，先列出分类和新文件名。
2. 双击列表中的分类可人工改判。待复核图片在确认类型前会跳过。
3. 核对后点击执行。重命名在原目录进行，映射表保存在所选根目录。
4. 点击撤销可按最近的映射表恢复。多次处理时请保留对应的 CSV。

识别主要依据白底人物轮廓、头部特征和边缘留白。建议先用图片副本检查效果，特别是浅色衣物、头顶贴边和复杂姿势。已带 SY、KZ 或 QS 标记的文件在常规流程中会跳过。映射表记录相对目录和文件名。

## 示例与自测

[下载合成示例图](sample.jpg)，放入任意商品子文件夹扫描。内置自测用四种合成轮廓覆盖三种类型和待复核分支。

~~~powershell
.\.venv\Scripts\python.exe smart_rename_by_pose.py --selftest
~~~

项目源码采用 [MIT 许可证](LICENSE)。
