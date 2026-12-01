# -*- coding: utf-8 -*-
"""
按类型智能重命名工具 (smart_rename_by_pose.py)
=================================================
用途：批量把多个文件夹内的白底电商模特图按 上半身(SY)/下半身(KZ)/全身(QS)
      自动分类，并按规则重命名： 前缀-文件夹名-序号（如 QS-2501-01.jpg）

分类原理（针对白底图）：
  1. 用"非白色像素"抠出人物主体轮廓（最大连通域）
  2. 信号A 头部在场？  人物是否顶到图片上缘(被裁) + 人脸检测/肤色/头形宽度
  3. 信号B 脚部落地？  人物下缘是否离开图片底边（底部留白 = 鞋子完整）
  判定：
     有头 + 有脚        -> QS 全身
     有头 + 裤子触底被裁 -> SY 上半身
     无头(顶到上缘) + 有脚 -> KZ 下半身
     信号矛盾            -> REVIEW 待人工复核（GUI 里可手动改判）

安全设计：
  * 默认 Dry-run：先预览新名字，确认后才执行
  * 自动生成 rename_mapping.csv（旧名->新名），支持一键撤销还原
  * 已是 SY/KZ/QS 开头的文件自动跳过（可重复执行）

用法：
  GUI:   双击 run.bat  或  python smart_rename_by_pose.py
  自测:  python smart_rename_by_pose.py --selftest
"""

import os
import re
import sys
import csv
import time
import queue
import threading
import tempfile
import argparse
from datetime import datetime

import numpy as np
import cv2

# ----------------------------------------------------------------------------
# 全局常量
# ----------------------------------------------------------------------------
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PREFIX_MAP = {"SY": "SY", "KZ": "KZ", "QS": "QS"}   # 类型 -> 文件名前缀
TYPE_LABEL = {"SY": "上半身", "KZ": "下半身", "QS": "全身", "REVIEW": "待复核"}
TOP_TOUCH_RATIO = 0.02      # 人物距上缘 < 2% 视为"顶到上缘被裁"
BOTTOM_TOUCH_RATIO = 0.02   # 人物距下缘 < 2% 视为"触底被裁"
REVIEW = "REVIEW"


# ----------------------------------------------------------------------------
# 中文路径安全的图片读写（cv2.imread 不支持中文路径，必须绕）
# ----------------------------------------------------------------------------
def imread_unicode(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


# ----------------------------------------------------------------------------
# 核心：单张图分类
# ----------------------------------------------------------------------------
class PoseClassifier:
    """白底模特图 上半身/下半身/全身 分类器（本地特征，零 API 成本）"""

    def __init__(self):
        cd = cv2.data.haarcascades
        self.cascades = []
        for name in ("haarcascade_frontalface_default.xml",
                     "haarcascade_profileface.xml"):
            p = os.path.join(cd, name)
            if os.path.exists(p):
                self.cascades.append(cv2.CascadeClassifier(p))

    # ---------- 基础：人物 mask + bbox ----------
    def _person_mask(self, img):
        """返回最大非白连通域的 mask 与 bbox；空白图返回 None"""
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = (gray < 235).astype(np.uint8) * 255
        # 形态学闭运算：填掉人物内部浅色小洞
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((5, 5), np.uint8))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if num <= 1:
            return None
        areas = stats[1:, cv2.CC_STAT_AREA]
        idx = 1 + int(np.argmax(areas))
        area = stats[idx, cv2.CC_STAT_AREA]
        if area < 0.005 * h * w:      # 主体太小，当作空白图
            return None
        x, y, bw, bh = (stats[idx, cv2.CC_STAT_LEFT], stats[idx, cv2.CC_STAT_TOP],
                        stats[idx, cv2.CC_STAT_WIDTH], stats[idx, cv2.CC_STAT_HEIGHT])
        return (labels == idx), (x, y, bw, bh)

    # ---------- 头部置信度 ----------
    def _head_score(self, img, person, bbox, top_touch):
        """返回 0~1 头部在场置信度"""
        h, w = img.shape[:2]
        x, y, bw, bh = bbox

        # 1) 人物顶到图片上缘 -> 头被裁掉，直接 0
        if top_touch:
            return 0.0

        # 2) 人脸检测（Haar，正脸+侧脸，只在人物上半区域找，提速）
        roi_y2 = max(1, int(y + bh * 0.5))
        roi = img[y:roi_y2, max(0, x - 10):min(w, x + bw + 10)]
        if roi.size:
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            roi_gray = cv2.equalizeHist(roi_gray)
            for casc in self.cascades:
                rects = casc.detectMultiScale(
                    roi_gray, scaleFactor=1.08, minNeighbors=5,
                    minSize=(int(bw * 0.08), int(bw * 0.08)))
                if len(rects) > 0:
                    return 1.0

        # 3) 头部肤色占比（YCrCb 肤色范围）
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        skin = ((ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173) &
                (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127))
        band_h = max(1, int(bh * 0.25))
        top_band = person[y:y + band_h, x:x + bw]
        if top_band.size:
            skin_ratio = float((top_band & skin[y:y + band_h, x:x + bw]).sum()) / top_band.sum()
            if skin_ratio > 0.15:
                return 0.85

        # 4) 头形：人物顶部 8% 的平均宽度 vs 肩部(22%~45%)最大宽度
        head_rows = person[y:y + max(1, int(bh * 0.08)), x:x + bw]
        sh_y1 = y + int(bh * 0.22)
        sh_y2 = y + int(bh * 0.45)
        shoulder_rows = person[sh_y1:sh_y2, x:x + bw]
        if head_rows.size and shoulder_rows.size:
            head_w = float(head_rows.any(axis=0).sum())
            shoulder_w = float(shoulder_rows.any(axis=0).sum())
            if shoulder_w > 0 and head_w < 0.55 * shoulder_w:
                return 0.75

        # 5) 顶部既留白又毫无头部特征 -> 低置信
        return 0.35

    # ---------- 主入口 ----------
    def classify(self, img):
        """img: BGR ndarray。返回 dict(type, head, feet, conf, reason)"""
        h, w = img.shape[:2]
        ret = {"type": REVIEW, "head": None, "feet": None,
               "conf": 0.0, "reason": ""}

        # 大图先缩到长边 1000 提速
        if max(h, w) > 1000:
            s = 1000.0 / max(h, w)
            img = cv2.resize(img, (int(w * s), int(h * s)),
                             interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]

        result = self._person_mask(img)
        if result is None:
            ret.update(reason="空白图/无人物主体", conf=0.0)
            return ret
        person, (x, y, bw, bh) = result

        top_touch = (y <= TOP_TOUCH_RATIO * h)
        bottom_touch = ((y + bh) >= h - BOTTOM_TOUCH_RATIO * h)

        head_conf = self._head_score(img, person, (x, y, bw, bh), top_touch)
        head = head_conf >= 0.5
        head_borderline = 0.3 <= head_conf < 0.5

        # 脚部：人物下缘离开图片底边 = 鞋子完整落地
        feet = (not bottom_touch)

        reasons = []
        reasons.append("顶部被裁" if top_touch else "顶部留白")
        reasons.append("底部被裁" if bottom_touch else "底部留白")
        reasons.append("头部置信%.2f" % head_conf)

        if head and feet:
            ret.update(type="QS", head=True, feet=True,
                       conf=round(min(head_conf, 0.95), 2),
                       reason="；".join(reasons))
        elif head and not feet:
            ret.update(type="SY", head=True, feet=False,
                       conf=round(head_conf * 0.9, 2),
                       reason="；".join(reasons))
        elif (not head) and feet:
            if head_borderline and not top_touch:
                # 顶部留白但头部特征弱 -> 拿不准，进复核
                ret.update(type=REVIEW, head=None, feet=feet,
                           conf=round(head_conf, 2),
                           reason="；".join(reasons) + "；头部信号弱")
            else:
                ret.update(type="KZ", head=False, feet=True,
                           conf=round(1.0 - head_conf * 0.5, 2),
                           reason="；".join(reasons))
        else:
            ret.update(type=REVIEW, head=False, feet=False, conf=0.3,
                       reason="；".join(reasons) + "；上下均被裁，无法判定")
        return ret


# ----------------------------------------------------------------------------
# 命名与重命名
# ----------------------------------------------------------------------------
INVALID_CHARS = re.compile(r'[\\/:*?"<>|\s]+')


def clean_folder_token(name):
    """文件夹名 -> 安全文件名片段：去空格与非法字符，保留中英文数字"""
    token = INVALID_CHARS.sub("_", name.strip())
    return token or "F"


def build_new_name(prefix, folder_token, seq, width, ext):
    return "{}-{}-{}{}".format(prefix, folder_token,
                               str(seq).zfill(width), ext)


NAMED_RE = re.compile(r'^(SY|KZ|QS)(.+?)[_-](\d{1,4})$', re.IGNORECASE)


def is_already_named(fname):
    base = os.path.splitext(fname)[0].upper()
    return base.startswith(("SY", "KZ", "QS"))


def parse_named_file(fname):
    """解析已按规则命名的文件 -> (prefix, folder_part, seq) 或 None
    兼容旧格式: SY外套A01_02.jpg / 新格式: SY-外套A01-02.jpg"""
    base, _ext = os.path.splitext(fname)
    m = NAMED_RE.match(base)
    if not m:
        return None
    # group(2) 可能带前导分隔符（新格式 SY-xxx 的连字符），去掉两端
    return m.group(1).upper(), m.group(2).strip("-_ "), m.group(3)


def scan_tree(root):
    """收集 root 下每个子文件夹(含 root 本层)的图片清单"""
    groups = []
    for dirpath, dirnames, filenames in os.walk(root):
        imgs = sorted(f for f in filenames
                      if os.path.splitext(f)[1].lower() in IMG_EXTS)
        if imgs:
            groups.append((dirpath, imgs))
    return groups


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------
def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    C = {
        "bg": "#f4f6f8", "panel": "#ffffff", "border": "#d7dde3",
        "text": "#1e293b", "muted": "#64748b",
        "blue": "#2563eb", "blue_d": "#1d4ed8",
        "green": "#16a34a", "amber": "#d97706", "red": "#dc2626",
        "row_sel": "#dbeafe",
    }

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("按类型智能重命名  SY/KZ/QS  v1.0")
            self.geometry("1180x760")
            self.configure(bg=C["bg"])

            self.root_dir = None
            self.records = []          # 每条: dict(folder, old, new, type, conf, reason, status, path)
            self.classifier = PoseClassifier()
            self.q = queue.Queue()
            self.worker = None
            self.thumb_photo = None

            self._build_ui()
            self.after(100, self._poll_queue)

        # ---------------- UI ----------------
        def _build_ui(self):
            style = ttk.Style(self)
            try:
                style.theme_use("clam")
            except Exception:
                pass

            # 顶栏
            top = tk.Frame(self, bg=C["panel"], bd=0,
                           highlightthickness=1,
                           highlightbackground=C["border"])
            top.pack(fill="x", padx=12, pady=(12, 8))
            tk.Label(top, text="📁 根目录：", bg=C["panel"],
                     fg=C["text"], font=("Microsoft YaHei", 10)) \
                .pack(side="left", padx=(10, 6), pady=10)
            self.var_dir = tk.StringVar(value="（未选择）")
            tk.Label(top, textvariable=self.var_dir, bg=C["panel"],
                     fg=C["muted"], font=("Microsoft YaHei", 10)) \
                .pack(side="left", pady=10)

            tk.Button(top, text="选择文件夹", command=self.pick_dir,
                      bg=C["blue"], fg="white", relief="flat",
                      activebackground=C["blue_d"], activeforeground="white",
                      font=("Microsoft YaHei", 10, "bold"),
                      padx=14, pady=4, cursor="hand2") \
                .pack(side="left", padx=10, pady=8)
            tk.Button(top, text="🔍 扫描并分类", command=self.start_scan,
                      bg=C["green"], fg="white", relief="flat",
                      activebackground="#15803d", activeforeground="white",
                      font=("Microsoft YaHei", 10, "bold"),
                      padx=14, pady=4, cursor="hand2") \
                .pack(side="left", pady=8)

            # 中部：左列表 + 右预览
            mid = tk.Frame(self, bg=C["bg"])
            mid.pack(fill="both", expand=True, padx=12, pady=4)

            # 列表
            list_wrap = tk.Frame(mid, bg=C["panel"], highlightthickness=1,
                                 highlightbackground=C["border"])
            list_wrap.pack(side="left", fill="both", expand=True)
            cols = ("folder", "old", "type", "new", "conf", "reason")
            self.tree = ttk.Treeview(list_wrap, columns=cols, show="headings",
                                     selectmode="browse")
            headers = {"folder": ("文件夹", 150), "old": ("当前文件名", 220),
                       "type": ("类型", 90), "new": ("新文件名(预览)", 240),
                       "conf": ("置信度", 60), "reason": ("判定依据", 300)}
            for k, (t, wd) in headers.items():
                self.tree.heading(k, text=t)
                self.tree.column(k, width=wd, anchor="w")
            vsb = ttk.Scrollbar(list_wrap, orient="vertical",
                                command=self.tree.yview)
            self.tree.configure(yscrollcommand=vsb.set)
            self.tree.pack(side="left", fill="both", expand=True,
                           padx=(8, 0), pady=8)
            vsb.pack(side="right", fill="y", pady=8, padx=(0, 8))
            self.tree.tag_configure("QS", foreground=C["blue"])
            self.tree.tag_configure("SY", foreground=C["green"])
            self.tree.tag_configure("KZ", foreground=C["amber"])
            self.tree.tag_configure(REVIEW, foreground=C["red"])
            self.tree.tag_configure("skip", foreground=C["muted"])
            self.tree.bind("<Double-1>", self.on_double_click)
            self.tree.bind("<<TreeviewSelect>>", self.on_select)

            # 右侧预览
            right = tk.Frame(mid, bg=C["panel"], highlightthickness=1,
                             highlightbackground=C["border"], width=300)
            right.pack(side="right", fill="y", padx=(8, 0))
            right.pack_propagate(False)
            tk.Label(right, text="图片预览", bg=C["panel"], fg=C["muted"],
                     font=("Microsoft YaHei", 10, "bold")) \
                .pack(pady=(10, 4))
            self.preview_label = tk.Label(right, bg="#eef1f5",
                                          text="（选中一行查看）",
                                          fg=C["muted"])
            self.preview_label.pack(fill="both", expand=True,
                                    padx=10, pady=(4, 10))

            # 进度条
            self.var_prog = tk.DoubleVar()
            self.prog = ttk.Progressbar(self, variable=self.var_prog,
                                        maximum=100)
            self.prog.pack(fill="x", padx=12)

            # 底部操作
            bot = tk.Frame(self, bg=C["bg"])
            bot.pack(fill="x", padx=12, pady=(6, 12))
            tk.Button(bot, text="▶ 执行重命名（正式）", command=self.do_rename,
                      bg=C["blue"], fg="white", relief="flat",
                      activebackground=C["blue_d"], activeforeground="white",
                      font=("Microsoft YaHei", 10, "bold"),
                      padx=16, pady=5, cursor="hand2") \
                .pack(side="left")
            tk.Button(bot, text="🔁 重新改名（旧规则文件）", command=self.do_re_rename,
                      bg="#eef1f5", fg=C["text"], relief="flat",
                      activebackground="#dbe3ec", activeforeground=C["text"],
                      font=("Microsoft YaHei", 10, "bold"),
                      padx=16, pady=5, cursor="hand2") \
                .pack(side="left", padx=8)
            tk.Button(bot, text="↩ 撤销还原", command=self.do_undo,
                      bg="#fee2e2", fg=C["red"], relief="flat",
                      activebackground="#fecaca", activeforeground=C["red"],
                      font=("Microsoft YaHei", 10, "bold"),
                      padx=16, pady=5, cursor="hand2") \
                .pack(side="left", padx=8)
            tk.Button(bot, text="📄 导出报告 CSV", command=self.export_report,
                      bg="#eef1f5", fg=C["text"], relief="flat",
                      activebackground="#dbe3ec", activeforeground=C["text"],
                      font=("Microsoft YaHei", 10),
                      padx=14, pady=5, cursor="hand2") \
                .pack(side="left")
            self.var_summary = tk.StringVar(value="提示：选根目录 → 扫描并分类 → 核对/双击改类型 → 执行重命名")
            tk.Label(self, textvariable=self.var_summary, bg=C["bg"],
                     fg=C["muted"], font=("Microsoft YaHei", 9),
                     anchor="w") \
                .pack(fill="x", padx=16, pady=(0, 8))

        # ---------------- 交互 ----------------
        def pick_dir(self):
            d = filedialog.askdirectory(title="选择包含多个商品文件夹的根目录")
            if d:
                self.root_dir = d
                self.var_dir.set(d)
                self.log("已选择根目录：" + d)

        def start_scan(self):
            if not self.root_dir:
                messagebox.showwarning("提示", "请先选择根目录")
                return
            if self.worker and self.worker.is_alive():
                messagebox.showinfo("提示", "正在扫描中，请稍候…")
                return
            self.records = []
            for iid in self.tree.get_children():
                self.tree.delete(iid)
            self.var_prog.set(0)
            self.worker = threading.Thread(target=self._scan_worker,
                                           args=(self.root_dir,), daemon=True)
            self.worker.start()
            self.log("开始扫描分类…")

        def _scan_worker(self, root):
            try:
                groups = scan_tree(root)
                total = sum(len(imgs) for _, imgs in groups)
                if total == 0:
                    self.q.put(("done", "未发现任何图片（jpg/png/webp/bmp）"))
                    return
                done = 0
                for dirpath, imgs in groups:
                    folder = os.path.basename(dirpath) or dirpath
                    token = clean_folder_token(folder)
                    # 该文件夹内每类型的序号（含已命名文件，避免冲突）
                    counters = {"SY": 0, "KZ": 0, "QS": 0}
                    for f in imgs:
                        base_u = os.path.splitext(f)[0].upper()
                        for p in ("SY", "KZ", "QS"):
                            if base_u.startswith(p):
                                counters[p] += 1
                    widths = {p: 2 if c < 99 else 3 for p, c in counters.items()}
                    for f in imgs:
                        path = os.path.join(dirpath, f)
                        ext = os.path.splitext(f)[1].lower()
                        rec = {"folder": folder, "token": token, "old": f,
                               "new": "", "ext": ext, "path": path,
                               "status": "ready"}
                        if is_already_named(f):
                            rec.update(type="SKIP", conf=1.0,
                                       reason="已按规则命名，跳过",
                                       status="skip")
                        else:
                            img = imread_unicode(path)
                            if img is None:
                                rec.update(type=REVIEW, conf=0.0,
                                           reason="读取失败(损坏/格式不支持)")
                            else:
                                r = self.classifier.classify(img)
                                rec.update(type=r["type"], conf=r["conf"],
                                           reason=r["reason"])
                                if r["type"] in counters:
                                    counters[r["type"]] += 1
                                    rec["new"] = build_new_name(
                                        PREFIX_MAP[r["type"]], token,
                                        counters[r["type"]],
                                        widths[r["type"]], ext)
                        self.q.put(("row", rec))
                        done += 1
                        if done % 5 == 0 or done == total:
                            self.q.put(("prog", done * 100.0 / total))
                self.q.put(("done", None))
            except Exception as e:
                self.q.put(("error", str(e)))

        def _poll_queue(self):
            try:
                while True:
                    kind, payload = self.q.get_nowait()
                    if kind == "row":
                        self._add_row(payload)
                    elif kind == "prog":
                        self.var_prog.set(payload)
                    elif kind == "done":
                        self.var_prog.set(100)
                        self._summarize()
                        if payload:
                            self.log(payload)
                        else:
                            self.log("扫描分类完成 ✔")
                    elif kind == "error":
                        messagebox.showerror("扫描出错", payload)
                self.after(100, self._poll_queue)
            except queue.Empty:
                self.after(100, self._poll_queue)

        def _add_row(self, rec):
            self.records.append(rec)
            tag = "skip" if rec["status"] == "skip" else rec["type"]
            disp_type = "跳过" if rec["status"] == "skip" else \
                TYPE_LABEL.get(rec["type"], rec["type"])
            self.tree.insert("", "end", tags=(tag,), values=(
                rec["folder"], rec["old"], disp_type,
                rec["new"] or "—",
                "{:.0%}".format(rec["conf"]) if rec["conf"] is not None else "—",
                rec["reason"]))

        def _summarize(self):
            n = {"SY": 0, "KZ": 0, "QS": 0, REVIEW: 0, "SKIP": 0}
            for r in self.records:
                n[r["type"]] = n.get(r["type"], 0) + 1
            self.var_summary.set(
                "共 {tot} 张｜全身 QS：{qs}｜上半身 SY：{sy}｜下半身 KZ：{kz}｜"
                "待复核：{rv}（红色，双击类型格可手动改）｜已跳过：{sk}".format(
                    tot=len(self.records), qs=n["QS"], sy=n["SY"],
                    kz=n["KZ"], rv=n[REVIEW], sk=n.get("SKIP", 0)))
            self.log("统计：{}".format(self.var_summary.get()))

        # 双击类型列 -> 改判
        def on_double_click(self, event):
            region = self.tree.identify("region", event.x, event.y)
            if region != "cell":
                return
            col = self.tree.identify_column(event.x)
            row_id = self.tree.identify_row(event.y)
            if not row_id or col != "#3":   # 第3列=类型
                return
            idx = self.tree.index(row_id)
            rec = self.records[idx]
            if rec["status"] == "skip":
                return
            # 弹小窗选类型
            win = tk.Toplevel(self)
            win.title("手动改判")
            win.configure(bg=C["panel"])
            win.resizable(False, False)
            win.transient(self)
            tk.Label(win, text=rec["old"], bg=C["panel"], fg=C["text"],
                     font=("Microsoft YaHei", 9), wraplength=250,
                     justify="left") \
                .pack(pady=(12, 6), padx=14)
            var = tk.StringVar(value=rec["type"])
            for val, txt in (("QS", "全身 QS"), ("SY", "上半身 SY"),
                             ("KZ", "下半身 KZ"), (REVIEW, "待复核")):
                tk.Radiobutton(win, text=txt, variable=var, value=val,
                               bg=C["panel"], fg=C["text"],
                               activebackground=C["panel"],
                               font=("Microsoft YaHei", 10)) \
                    .pack(anchor="w", padx=40)
            def apply():
                rec["type"] = var.get()
                rec["reason"] = "手动改判"
                win.destroy()
                self._rebuild_new_names()
            tk.Button(win, text="确定", command=apply, bg=C["blue"],
                      fg="white", relief="flat", font=("Microsoft YaHei", 10, "bold"),
                      padx=14, cursor="hand2") \
                .pack(pady=8)
            # 按内容自动定尺寸后，居中到主窗口，避免飘出屏幕外
            win.update_idletasks()
            w, h = win.winfo_reqwidth(), win.winfo_reqheight()
            px = self.winfo_rootx() + (self.winfo_width() - w) // 2
            py = self.winfo_rooty() + (self.winfo_height() - h) // 3
            win.geometry("+{}+{}".format(max(px, 0), max(py, 0)))
            win.grab_set()

        def _rebuild_new_names(self):
            """改判后按文件夹重新编号并刷新整表"""
            # 清空各文件夹计数重算
            by_folder = {}
            for rec in self.records:
                by_folder.setdefault(rec["folder"], []).append(rec)
            for folder, recs in by_folder.items():
                counters = {"SY": 0, "KZ": 0, "QS": 0}
                for rec in recs:
                    if rec["status"] == "skip":
                        base_u = os.path.splitext(rec["old"])[0].upper()
                        for p in ("SY", "KZ", "QS"):
                            if base_u.startswith(p):
                                counters[p] += 1
                widths = {p: 2 if c < 99 else 3 for p, c in counters.items()}
                for rec in recs:
                    if rec["status"] == "skip" or rec["type"] not in counters:
                        rec["new"] = ""
                        continue
                    counters[rec["type"]] += 1
                    rec["new"] = build_new_name(
                        PREFIX_MAP[rec["type"]], rec["token"],
                        counters[rec["type"]], widths[rec["type"]], rec["ext"])
            # 刷新 tree
            children = self.tree.get_children("")
            for row_id, rec in zip(children, self.records):
                disp_type = "跳过" if rec["status"] == "skip" else \
                    TYPE_LABEL.get(rec["type"], rec["type"])
                self.tree.item(row_id, tags=(rec["type"],), values=(
                    rec["folder"], rec["old"], disp_type,
                    rec["new"] or "—",
                    "{:.0%}".format(rec["conf"]) if rec["conf"] is not None else "—",
                    rec["reason"]))
            self._summarize()

        # 选中行 -> 预览图
        def on_select(self, _evt):
            sel = self.tree.selection()
            if not sel:
                return
            idx = self.tree.index(sel[0])
            rec = self.records[idx]
            try:
                from PIL import Image, ImageTk
                img = Image.open(rec["path"])
                img.thumbnail((270, 420))
                self.thumb_photo = ImageTk.PhotoImage(img)
                self.preview_label.configure(image=self.thumb_photo, text="")
            except Exception as e:
                self.preview_label.configure(image="", text="预览失败\n" + str(e))

        # ---------------- 执行重命名 ----------------
        def do_rename(self):
            todo = [r for r in self.records
                    if r["status"] != "skip" and r["new"] and r["type"] in PREFIX_MAP]
            review = [r for r in self.records if r["type"] == REVIEW]
            if not todo:
                messagebox.showinfo("提示", "没有可重命名的文件（先扫描分类）")
                return
            msg = ("即将重命名 {} 个文件。\n".format(len(todo)))
            if review:
                msg += ("⚠ 有 {} 张【待复核】图不会改名（可在列表中双击类型手动改判后"
                        "重新执行）。\n".format(len(review)))
            msg += "撤销方式：点击【↩ 撤销还原】或用 rename_mapping.csv。\n\n确认执行？"
            if not messagebox.askyesno("确认执行重命名", msg):
                return
            mapping_path = os.path.join(self.root_dir,
                                        "rename_mapping_{}.csv".format(
                                            datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
            done, failed = 0, []
            with open(mapping_path, "w", newline="", encoding="utf-8-sig") as fcsv:
                w = csv.writer(fcsv)
                w.writerow(["文件夹", "旧文件名", "新文件名", "类型", "时间"])
                for rec in todo:
                    old_path = rec["path"]
                    new_path = os.path.join(os.path.dirname(old_path), rec["new"])
                    # 目标名冲突 -> 尾号递增
                    if os.path.exists(new_path) and old_path != new_path:
                        stem, ext = os.path.splitext(rec["new"])
                        k = 1
                        while os.path.exists(new_path):
                            new_path = os.path.join(
                                os.path.dirname(old_path),
                                "{}_{}{}".format(stem, k, ext))
                            k += 1
                        rec["new"] = os.path.basename(new_path)
                    try:
                        os.rename(old_path, new_path)
                        rec["path"] = new_path
                        rec["status"] = "renamed"
                        w.writerow([os.path.relpath(os.path.dirname(new_path), self.root_dir),
                                    rec["old"], rec["new"],
                                    rec["type"],
                                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
                        done += 1
                    except Exception as e:
                        failed.append((rec["old"], str(e)))
            # 刷新表
            children = self.tree.get_children("")
            for row_id, rec in zip(children, self.records):
                if rec["status"] == "renamed":
                    vals = list(self.tree.item(row_id, "values"))
                    self.tree.item(row_id, tags=("skip",))
            self.log("重命名完成：成功 {} 个，失败 {} 个。映射表：{}".format(
                done, len(failed), mapping_path))
            if failed:
                self.log("失败清单：" + "; ".join("{} -> {}".format(a, b)
                                                 for a, b in failed[:10]))
            messagebox.showinfo("完成",
                                "成功 {} 个，失败 {} 个。\n映射表已保存：\n{}".format(
                                    done, len(failed), mapping_path))

        # ---------------- 重新改名：旧规则文件 -> 新规则 ----------------
        def do_re_rename(self):
            """把"跳过"里已按旧规则命名的文件，按新规则(SY-文件夹-序号)再改一遍"""
            todo = []
            for rec in self.records:
                if rec["status"] not in ("skip", "ready", "renamed"):
                    continue
                parsed = parse_named_file(rec["old"])
                if not parsed:
                    continue
                prefix, folder_part, seq = parsed
                width = max(2, len(seq))
                new = build_new_name(prefix, clean_folder_token(folder_part),
                                     int(seq), width, rec["ext"])
                if new == rec["old"]:
                    continue    # 已是新格式，无需动
                todo.append((rec, new))
            if not todo:
                messagebox.showinfo(
                    "提示", "没有需要重新改名的文件。\n"
                    "（“跳过”状态的旧规则文件会先扫描出来才有）")
                return
            sample = "\n".join("  {}  →  {}".format(r["old"], n)
                               for r, n in todo[:3])
            more = "\n  …等共 {} 个".format(len(todo)) if len(todo) > 3 else ""
            if not messagebox.askyesno(
                    "确认重新改名",
                    "将把 {} 个旧规则命名的文件改为新格式：\n\n{}{}\n\n"
                    "撤销方式：【↩ 撤销还原】或 rename_mapping.csv\n确认执行？"
                    .format(len(todo), sample, more)):
                return
            mapping_path = os.path.join(
                self.root_dir,
                "rename_mapping_{}.csv".format(
                    datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
            done, failed = 0, []
            with open(mapping_path, "w", newline="", encoding="utf-8-sig") as fcsv:
                w = csv.writer(fcsv)
                w.writerow(["文件夹", "旧文件名", "新文件名", "类型", "时间"])
                for rec, new in todo:
                    old_path = rec["path"]
                    new_path = os.path.join(os.path.dirname(old_path), new)
                    if os.path.exists(new_path) and new_path != old_path:
                        failed.append((rec["old"], "目标名已存在：" + new))
                        continue
                    try:
                        os.rename(old_path, new_path)
                        w.writerow([os.path.relpath(os.path.dirname(new_path), self.root_dir),
                                    rec["old"], new,
                                    rec["type"],
                                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
                        rec["old"] = new
                        rec["path"] = new_path
                        rec["status"] = "renamed"
                        done += 1
                    except Exception as e:
                        failed.append((rec["old"], str(e)))
            # 刷新列表里改名过的行
            for row_id, rec in zip(self.tree.get_children(""), self.records):
                if rec["status"] == "renamed":
                    vals = list(self.tree.item(row_id, "values"))
                    vals[1] = rec["old"]
                    self.tree.item(row_id, values=vals)
            self.log("重新改名完成：成功 {} 个，失败 {} 个。映射表：{}".format(
                done, len(failed), mapping_path))
            if failed:
                self.log("失败清单：" + "; ".join(
                    "{} -> {}".format(a, b) for a, b in failed[:10]))
            messagebox.showinfo(
                "完成", "成功 {} 个，失败 {} 个。\n映射表已保存：\n{}".format(
                    done, len(failed), mapping_path))

        # ---------------- 撤销 ----------------
        def do_undo(self):
            if not self.root_dir:
                messagebox.showwarning("提示", "请先选择根目录")
                return
            maps = sorted(f for f in os.listdir(self.root_dir)
                          if f.startswith("rename_mapping_") and f.endswith(".csv"))
            if not maps:
                messagebox.showwarning("提示", "根目录下没有找到 rename_mapping_*.csv")
                return
            path = os.path.join(self.root_dir, maps[-1])
            if not messagebox.askyesno(
                    "确认撤销",
                    "将按最近一次映射表还原文件名：\n{}\n\n（从后往前还原，"
                    "若中途有手动改名可能失败）\n确认撤销？".format(path)):
                return
            rows = []
            with open(path, "r", encoding="utf-8-sig") as fcsv:
                r = csv.reader(fcsv)
                next(r, None)
                rows = [(row[0], row[1], row[2]) for row in r if len(row) >= 3]
            ok, fail = 0, 0
            for folder, old, new in reversed(rows):
                try:
                    root = os.path.realpath(self.root_dir)
                    directory = os.path.realpath(os.path.join(root, folder))
                    if os.path.commonpath((root, directory)) != root:
                        raise ValueError("映射路径超出所选目录")
                    if any(os.path.basename(name) != name or name in ("", ".", "..")
                           for name in (old, new)):
                        raise ValueError("映射中的文件名不合法")
                    src = os.path.join(directory, new)
                    dst = os.path.join(directory, old)
                    if directory != root and not os.path.exists(src) and folder == os.path.basename(root):
                        # 兼容旧版映射：根目录图片曾记录为根目录名称。
                        src = os.path.join(root, new)
                        dst = os.path.join(root, old)
                    if os.path.exists(dst):
                        raise FileExistsError(dst)
                    os.rename(src, dst)
                    ok += 1
                except (OSError, ValueError):
                    fail += 1
            self.log("撤销完成：还原 {} 个，失败 {} 个（依据 {}）".format(
                ok, fail, os.path.basename(path)))
            messagebox.showinfo("撤销完成", "还原 {} 个，失败 {} 个".format(ok, fail))

        # ---------------- 导出报告 ----------------
        def export_report(self):
            if not self.records:
                messagebox.showinfo("提示", "先扫描分类，才有报告可导出")
                return
            path = filedialog.asksaveasfilename(
                title="保存报告", defaultextension=".csv",
                initialfile="分类报告_{}.csv".format(
                    datetime.now().strftime("%Y%m%d_%H%M%S_%f")),
                filetypes=[("CSV", "*.csv")])
            if not path:
                return
            with open(path, "w", newline="", encoding="utf-8-sig") as fcsv:
                w = csv.writer(fcsv)
                w.writerow(["文件夹", "文件名", "类型", "新文件名", "置信度", "判定依据"])
                for r in self.records:
                    w.writerow([r["folder"], r["old"],
                                TYPE_LABEL.get(r["type"], r["type"]),
                                r["new"] or "—",
                                r["conf"], r["reason"]])
            self.log("报告已导出：" + path)
            messagebox.showinfo("完成", "报告已保存：\n" + path)

        def log(self, msg):
            try:
                print("[{}] {}".format(datetime.now().strftime("%H:%M:%S"), msg))
            except Exception:
                pass

    app = App()
    app.mainloop()


# ----------------------------------------------------------------------------
# 自测模式：合成三种姿态的白底图，验证分类逻辑
# ----------------------------------------------------------------------------
def make_synthetic(kind, size=(800, 600)):
    """kind: full / upper / lower。白底 + 简笔人形（肤色头 + 深色身体）"""
    import PIL.Image as PImage
    import PIL.ImageDraw as PDraw
    w, h = size
    img = PImage.new("RGB", (w, h), (250, 250, 250))
    d = PDraw.Draw(img)
    skin = (224, 172, 140)
    body = (60, 70, 90)
    cx = w // 2

    if kind == "full":
        # 头(留白在上) + 脖子 + 躯干 + 腿 + 鞋(留白在下)
        head_top, head_bot = 40, 110                       # 头
        sh_top, sh_bot = 130, 300                          # 肩/躯干
        leg_top, leg_bot = 300, 520                        # 腿
        foot_bot = 550                                     # 鞋底(距底边50)
        d.ellipse([cx - 38, head_top, cx + 38, head_bot], fill=skin)
        d.rectangle([cx - 15, head_bot - 5, cx + 15, sh_top + 10], fill=skin)
        d.rounded_rectangle([cx - 120, sh_top, cx + 120, sh_bot], 40, fill=body)
        d.rectangle([cx - 90, leg_top, cx + 90, leg_bot], fill=(45, 50, 65))
        d.rounded_rectangle([cx - 95, leg_bot - 10, cx + 95, foot_bot], 12,
                            fill=(30, 30, 35))
    elif kind == "upper":
        # 头(留白在上) + 脖子 + 躯干，裤子直达图片底边（触底被裁）
        head_top, head_bot = 40, 110
        sh_top, sh_bot = 130, 320
        d.ellipse([cx - 38, head_top, cx + 38, head_bot], fill=skin)
        d.rectangle([cx - 15, head_bot - 5, cx + 15, sh_top + 10], fill=skin)
        d.rounded_rectangle([cx - 120, sh_top, cx + 120, sh_bot], 40, fill=body)
        d.rectangle([cx - 95, sh_bot, cx + 95, h], fill=(45, 50, 65))  # 直到底边
    else:  # lower
        # 无头：衣摆从图片上缘开始（触顶被裁） + 腿 + 鞋(留白在下)
        leg_bot, foot_bot = 500, 550
        d.rectangle([cx - 130, 0, cx + 130, 260], fill=body)          # 衣摆，从上缘开始
        d.rectangle([cx - 90, 260, cx + 90, leg_bot], fill=(45, 50, 65))
        d.rounded_rectangle([cx - 95, leg_bot - 10, cx + 95, foot_bot], 12,
                            fill=(30, 30, 35))
    return np.array(img)[:, :, ::-1].copy()    # RGB -> BGR


def selftest():
    print("=" * 60)
    print("自测：合成三种姿态白底图 -> 分类器判定")
    print("=" * 60)
    clf = PoseClassifier()
    cases = [
        ("full", "QS", "全身"),
        ("upper", "SY", "上半身"),
        ("lower", "KZ", "下半身"),
    ]
    passed = 0
    for kind, expect, cname in cases:
        img = make_synthetic(kind)
        r = clf.classify(img)
        ok = (r["type"] == expect)
        passed += ok
        print("[{}] {}  期望 {} -> 实得 {}  conf={:.2f}  ({})".format(
            "PASS" if ok else "FAIL", cname, expect, r["type"],
            r["conf"], r["reason"]))
    # 边界用例：上下都被裁（无法判定）-> REVIEW
    w, h = 600, 800
    import PIL.Image as PImage
    import PIL.ImageDraw as PDraw
    img = PImage.new("RGB", (w, h), (250, 250, 250))
    PDraw.Draw(img).rectangle([200, 0, 400, h], fill=(60, 70, 90))
    r = clf.classify(np.array(img)[:, :, ::-1].copy())
    ok = (r["type"] == REVIEW)
    passed += ok
    print("[{}] 上下均被裁  期望 REVIEW -> 实得 {}  ({})".format(
        "PASS" if ok else "FAIL", r["type"], r["reason"]))

    # 命名函数单测
    n = build_new_name("QS", "2501", 3, 2, ".jpg")
    assert n == "QS-2501-03.jpg", n
    n2 = build_new_name("SY", "女款 长袖", 12, 3, ".png")
    print("命名示例：", n, "/", n2)
    assert clean_folder_token("a b/c:d") == "a_b_c_d"
    # 重新改名解析单测（旧格式_分隔 / 新格式-分隔 / 非规则文件）
    assert parse_named_file("SY外套A01_02.jpg") == ("SY", "外套A01", "02")
    assert parse_named_file("SY-外套A01-02.jpg") == ("SY", "外套A01", "02")
    assert parse_named_file("QS样衣B02_01.jpg") == ("QS", "样衣B02", "01")
    assert parse_named_file("KZ-2501-123.webp") == ("KZ", "2501", "123")
    assert parse_named_file("photo (12).jpg") is None
    assert parse_named_file("IMG00001.jpg") is None
    print("重新改名解析单测 PASS")
    print("=" * 60)
    print("结果：{}/{} 通过".format(passed, 4))
    return passed == 4


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true",
                    help="后台自测：合成图验证分类逻辑，不启动 GUI")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    run_gui()
