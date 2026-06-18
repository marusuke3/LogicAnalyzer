#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import struct
from pathlib import Path
import subprocess
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton, QSpinBox, QFileDialog, QMessageBox,
    QFrame, QScrollBar
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class CaptureWorker(QThread):
    """Worker thread for running capture without blocking UI"""
    finished = pyqtSignal()
    error = pyqtSignal(str)
    success = pyqtSignal(str, str)
    
    def __init__(self, clogi_exe, clk_speed, trg_type, trg_cond, trg_sel, output_path):
        super().__init__()
        self.clogi_exe = clogi_exe
        self.clk_speed = clk_speed
        self.trg_type = trg_type
        self.trg_cond = trg_cond
        self.trg_sel = trg_sel
        self.output_path = output_path
     
    def run(self):
        try:
            cmd = [
                str(self.clogi_exe),
                "-s", str(self.clk_speed),
                "-t", str(self.trg_type),
                "-c", str(self.trg_cond),
                "-p", str(self.trg_sel),
                "-o", self.output_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                lga_path = str(Path(self.output_path).parent / f"{Path(self.output_path).name}.lga")
                lgd_path = str(Path(self.output_path).parent / f"{Path(self.output_path).name}.lgd")
                
                if Path(lga_path).exists() and Path(lgd_path).exists():
                    self.success.emit(lga_path, lgd_path)
                else:
                    self.error.emit("出力ファイルが見つかりません")
            else:
                self.error.emit(f"clogi実行エラー:\n{result.stderr}")
        except subprocess.TimeoutExpired:
            self.error.emit("キャプチャがタイムアウトしました")
        except Exception as e:
            self.error.emit(f"エラー: {str(e)}")
        finally:
            self.finished.emit()


from PyQt5.QtCore import pyqtSignal

class WaveformCanvas(FigureCanvas):
    debug_signal = pyqtSignal(str)

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(12, 7), dpi=100, facecolor='white')
        super().__init__(self.fig)
        self.setParent(parent)

        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_MouseTracking, True)

        # カーソル状態
        self.cursor_enabled = False
        self.cursor1_sample = None
        self.cursor2_sample = None
        self.dragging_cursor = None

        # データ
        self.sample_rate = None
        self.indices = None
        self.time = None

        # Line2D カーソル（全チャンネル用）
        self.cursor1_lines = []
        self.cursor2_lines = []

        # イベント
        self.mpl_connect("button_press_event", self.on_mouse_press)
        self.mpl_connect("button_release_event", self.on_mouse_release)

        self.visible_channels = 16      # 画面に表示するチャンネル数
        self.channel_offset = 0         # 何 ch 目から表示するか

    # ====== カーソル Line2D 作成 ======
    def create_cursor_lines(self):
        self.cursor1_lines = []
        self.cursor2_lines = []

        for ax in self.fig.axes:
            c1 = ax.axvline(0, color="red", linewidth=1.5)
            c2 = ax.axvline(0, color="blue", linewidth=1.5)
            self.cursor1_lines.append(c1)
            self.cursor2_lines.append(c2)

    # ====== カーソル位置更新 ======
    def update_cursor_positions(self):
        if not self.cursor_enabled or self.time is None:
            return

        # C1
        if self.cursor1_sample is not None:
            local = self.sample_to_local(self.cursor1_sample)
            if local is not None:
                x = self.time[local]
                for line in self.cursor1_lines:
                    line.set_xdata([x, x])

        # C2
        if self.cursor2_sample is not None:
            local = self.sample_to_local(self.cursor2_sample)
            if local is not None:
                x = self.time[local]
                for line in self.cursor2_lines:
                    line.set_xdata([x, x])

        self.draw()

        self.emit_cursor_info()
    def emit_cursor_info(self):
        if not self.cursor_enabled or self.time is None:
            self.debug_signal.emit("Ready")
            return

        # C1
        if self.cursor1_sample is not None:
            t1 = self.cursor1_sample / self.sample_rate
            msg1 = f"C1: {self.cursor1_sample} samp  ({t1:.6g} s)"
        else:
            msg1 = "C1: ---"

        # C2
        if self.cursor2_sample is not None:
            t2 = self.cursor2_sample / self.sample_rate
            msg2 = f"C2: {self.cursor2_sample} samp  ({t2:.6g} s)"
        else:
            msg2 = "C2: ---"

        # Δt
        if self.cursor1_sample is not None and self.cursor2_sample is not None:
            dt = abs(t2 - t1)
            msg3 = f"Δt: {dt:.6g} s"
        else:
            msg3 = "Δt: ---"

        self.debug_signal.emit(f"{msg1}   |   {msg2}   |   {msg3}")

    # ====== 絶対サンプル → ローカル index ======
    def sample_to_local(self, sample):
        if self.indices is None or len(self.indices) == 0:
            return None

        # 挿入位置を取得
        pos = np.searchsorted(self.indices, sample)

        # 範囲外なら端に寄せる
        if pos <= 0:
            return 0
        if pos >= len(self.indices):
            return len(self.indices) - 1

        # 手前と次のどちらが近いかで決める
        before = self.indices[pos - 1]
        after = self.indices[pos]

        if abs(after - sample) < abs(sample - before):
            return pos
        else:
            return pos - 1

    # ====== 描画（plot_window から呼ばれる） ======
    def plot_window(self, display_data, indices, sample_rate):
        self.fig.clear()

        self.sample_rate = sample_rate
        self.indices = indices
        self.time = indices / sample_rate

        num_probes = 32
        start_ch = self.channel_offset
        end_ch = min(start_ch + self.visible_channels, 32)

        for i in range(start_ch, end_ch):
            ax = self.fig.add_subplot(self.visible_channels, 1, (i - start_ch) + 1)
            probe_data = (display_data >> i) & 1

            # 波形描画（step + fill）
            ax.step(self.time, probe_data, where='post', linewidth=1.2, color="#0078d4")
            ax.fill_between(self.time, 0, probe_data, step='post', alpha=0.4, color="#0078d4")

            # ★ 追加：縦軸を常に 0〜1 に固定
            ax.set_ylim(0, 1)

            # 縦軸ラベル復活
            ax.set_ylabel(f"CH{i}", rotation=0, labelpad=20)

            # 目盛り削除
            ax.set_yticks([])
            ax.set_yticklabels([])

            # 目盛り削除（最下段以外）
            if (i - start_ch) < (self.visible_channels - 1):
                ax.set_xticklabels([])
            else:
                ax.tick_params(axis='x', labelsize=8)
                ax.set_xlabel("time(s)")     # ★ 横軸ラベルを追加

        # カーソル再アタッチ
        self.create_cursor_lines()
        self.update_cursor_positions()

        # ★ 追加：X 軸を現在の time 範囲に合わせて強制スケール
        for ax in self.fig.axes:
            ax.set_xlim(self.time[0], self.time[-1])

        self.fig.tight_layout(pad=0.3)
        self.draw()

    # ====== マウスイベント ======
    def on_mouse_press(self, event):
        if not self.cursor_enabled or event.xdata is None:
            return

        x = event.xdata
        sample = int(x * self.sample_rate)

        local1 = self.sample_to_local(self.cursor1_sample)
        local2 = self.sample_to_local(self.cursor2_sample)

        d1 = abs(self.time[local1] - x) if local1 is not None else 999
        d2 = abs(self.time[local2] - x) if local2 is not None else 999

        threshold = (self.time[-1] - self.time[0]) / 100

        if d1 < d2 and d1 < threshold:
            self.dragging_cursor = "C1"
            self.debug_signal.emit("Grab C1")
        elif d2 < d1 and d2 < threshold:
            self.dragging_cursor = "C2"
            self.debug_signal.emit("Grab C2")
        else:
            if self.cursor1_sample is None:
                self.cursor1_sample = sample
                self.debug_signal.emit("Place C1")
            elif self.cursor2_sample is None:
                self.cursor2_sample = sample
                self.debug_signal.emit("Place C2")
            else:
                self.cursor1_sample = sample
                self.debug_signal.emit("Move C1")

        self.update_cursor_positions()
        self.emit_cursor_info()   # ← 追加

    def mouseMoveEvent(self, event):
        if not self.cursor_enabled or self.dragging_cursor is None:
            return

        x = event.pos().x()
        ax = self.fig.axes[0]
        inv = ax.transData.inverted()
        xdata, _ = inv.transform((x, 0))

        if xdata is None:
            return

        sample = int(xdata * self.sample_rate)

        if self.dragging_cursor == "C1":
            self.cursor1_sample = sample
            self.debug_signal.emit("Dragging C1…")
        else:
            self.cursor2_sample = sample
            self.debug_signal.emit("Dragging C2…")

        self.update_cursor_positions()

    def on_mouse_release(self, event):
        self.dragging_cursor = None
        self.debug_signal.emit("Ready")
        self.emit_cursor_info()   # ← 追加

class ClogiAnalyzerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.clogi_exe = Path(__file__).parent / "clogi.exe"
        self.current_lga_path = None
        self.current_lgd_path = None
        self.capture_worker = None

        # ズーム・スライド状態
        self.zoom_level = 1.0
        self.view_offset = 0
        self.max_display_points = 10000
        self.total_samples = 0

        self.first_show = True   # ★ 初回表示フラグ

        self.init_ui()
    
    def init_ui(self):
        self.setWindowTitle("Logic Analyzer - Clogi")
        self.setGeometry(100, 100, 1200, 900)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)
        
        # ===== Settings toolbar =====
        settings_frame = QFrame()
        settings_frame.setStyleSheet("QFrame { background-color: #f5f5f5; border-bottom: 1px solid #ddd; }")
        settings_layout = QHBoxLayout()
        settings_layout.setContentsMargins(10, 8, 10, 8)
        settings_layout.setSpacing(15)
        settings_frame.setLayout(settings_layout)
        
        # Clock Speed（上にラベル、下に小型ボタン）
        clk_box = QVBoxLayout()
        clk_box.setContentsMargins(0, 0, 0, 3)   # ★ 追加
        clk_box.setSpacing(1)                    # ★ 少し詰める
        clk_label = QLabel("Clock")
        clk_label.setAlignment(Qt.AlignCenter)

        self.clk_combo = QComboBox()
        self.clk_combo.setFixedWidth(90)
        self.clk_combo.setFixedHeight(18)
        self.clk_combo.addItems([
            "100MHz", "50MHz", "25MHz", "16.6MHz", "12.5MHz", "10MHz",
            "8.3MHz", "5MHz", "3.84MHz", "2MHz", "1MHz", "500KHz",
            "100KHz", "10KHz", "1KHz", "EXT"
        ])
        self.clk_combo.setCurrentIndex(0)

        clk_box.addWidget(clk_label)
        clk_box.addWidget(self.clk_combo)

        settings_layout.addLayout(clk_box)
        
        # Separator
        def add_sep():
            sep = QFrame()
            sep.setStyleSheet("QFrame { background-color: #ddd; }")
            sep.setFixedWidth(1)
            sep.setFixedHeight(20)
            settings_layout.addWidget(sep)

        add_sep()
        
        # Trigger Type（2段）
        trg_type_box = QVBoxLayout()
        trg_type_box.setContentsMargins(0, 0, 0, 3)
        trg_type_box.setSpacing(1)

        trg_type_label = QLabel("Trig Type")
        trg_type_label.setAlignment(Qt.AlignCenter)

        self.trg_type_combo = QComboBox()
        self.trg_type_combo.addItems(["TOP", "CENTER", "LAST"])
        self.trg_type_combo.setFixedWidth(90)
        self.trg_type_combo.setFixedHeight(18)

        trg_type_box.addWidget(trg_type_label)
        trg_type_box.addWidget(self.trg_type_combo)
        settings_layout.addLayout(trg_type_box)
        
        add_sep()
        
        # Trigger Cond（2段）
        trg_cond_box = QVBoxLayout()
        trg_cond_box.setContentsMargins(0, 0, 0, 3)
        trg_cond_box.setSpacing(1)

        trg_cond_label = QLabel("Trig Cond")
        trg_cond_label.setAlignment(Qt.AlignCenter)

        self.trg_cond_combo = QComboBox()
        self.trg_cond_combo.addItems(["↑ (Rise)", "↓ (Fall)", "H (High)", "L (Low)"])
        self.trg_cond_combo.setFixedWidth(90)
        self.trg_cond_combo.setFixedHeight(18)

        trg_cond_box.addWidget(trg_cond_label)
        trg_cond_box.addWidget(self.trg_cond_combo)
        settings_layout.addLayout(trg_cond_box)
        
        add_sep()
        
        # Probe（2段）
        probe_box = QVBoxLayout()
        probe_box.setContentsMargins(0, 0, 0, 3)
        probe_box.setSpacing(1)

        probe_label = QLabel("Probe")
        probe_label.setAlignment(Qt.AlignCenter)

        self.trg_sel_spin = QSpinBox()
        self.trg_sel_spin.setMinimum(0)
        self.trg_sel_spin.setMaximum(15)
        self.trg_sel_spin.setFixedWidth(90)
        self.trg_sel_spin.setFixedHeight(18)

        probe_box.addWidget(probe_label)
        probe_box.addWidget(self.trg_sel_spin)
        settings_layout.addLayout(probe_box)
        
        add_sep()
        
        # Output path
        settings_layout.addWidget(QLabel("Output:"))
        self.output_path_label = QLabel("test")
        settings_layout.addWidget(self.output_path_label)
        
        browse_btn = QPushButton("📁")
        browse_btn.setMaximumWidth(80)
        browse_btn.clicked.connect(self.select_output_path)
        settings_layout.addWidget(browse_btn)
        
        settings_layout.addStretch()

        # ===== 操作ボタン群 =====
        # スライド
        left_btn = QPushButton("◀")
        left_btn.setMaximumWidth(60)
        left_btn.clicked.connect(self.slide_left)
        settings_layout.addWidget(left_btn)

        right_btn = QPushButton("▶")
        right_btn.setMaximumWidth(60)
        right_btn.clicked.connect(self.slide_right)
        settings_layout.addWidget(right_btn)

        # ズーム
        zoom_in_btn = QPushButton("＋")
        zoom_in_btn.setMaximumWidth(60)
        zoom_in_btn.clicked.connect(self.zoom_in)
        settings_layout.addWidget(zoom_in_btn)

        zoom_out_btn = QPushButton("－")
        zoom_out_btn.setMaximumWidth(60)
        zoom_out_btn.clicked.connect(self.zoom_out)
        settings_layout.addWidget(zoom_out_btn)

        zoom_to_cursor_btn = QPushButton("⇉")
        zoom_to_cursor_btn.setMaximumWidth(60)
        zoom_to_cursor_btn.clicked.connect(self.zoom_to_cursors)
        settings_layout.addWidget(zoom_to_cursor_btn)

        # ★ 追加：Fit（全体表示）
        fit_btn = QPushButton("⤢")
        fit_btn.setMaximumWidth(60)
        fit_btn.clicked.connect(self.zoom_reset)
        settings_layout.addWidget(fit_btn)

        # カーソル ON/OFF
        cursor_btn = QPushButton("CUR")
        cursor_btn.setMaximumWidth(80)
        cursor_btn.clicked.connect(self.toggle_cursor)
        settings_layout.addWidget(cursor_btn)

        # Capture / Test / Show
        capture_btn = QPushButton("▶")
        capture_btn.setMaximumWidth(80)
        capture_btn.clicked.connect(self.run_capture)
        settings_layout.addWidget(capture_btn)
        
        test_btn = QPushButton("Load")
        test_btn.setMaximumWidth(80)
        test_btn.clicked.connect(self.load_test_data)
        settings_layout.addWidget(test_btn)

        save_btn = QPushButton("Save")
        save_btn.setMaximumWidth(80)
        save_btn.clicked.connect(self.save_current_files)
        settings_layout.addWidget(save_btn)
        
        show_btn = QPushButton("📊")
        show_btn.setMaximumWidth(80)
        show_btn.clicked.connect(self.show_graph)
        settings_layout.addWidget(show_btn)
        
        main_layout.addWidget(settings_frame)
        
    # ===== Graph area =====
        graph_widget = QWidget()
        graph_layout = QHBoxLayout(graph_widget)
        graph_layout.setContentsMargins(0, 0, 0, 0)
        graph_layout.setSpacing(0)

        self.canvas = WaveformCanvas(self)
        self.canvas.setSizePolicy(1, 1)

        # ★ 追加：初期状態でカーソル ON
        self.canvas.cursor_enabled = True

        self.ch_scroll = QScrollBar(Qt.Vertical)
        self.ch_scroll.setMinimum(0)
        self.ch_scroll.setMaximum(32 - 16)
        self.ch_scroll.setValue(0)
        self.ch_scroll.valueChanged.connect(self.on_scroll_changed)

        graph_layout.addWidget(self.canvas, 1)
        graph_layout.addWidget(self.ch_scroll)

        main_layout.addWidget(graph_widget, 1)
        
        # ===== Status bar =====
        self.statusBar().showMessage("Ready")
        
        self.apply_stylesheet()
    
        self.canvas.debug_signal.connect(self.on_debug_message)


    def on_scroll_changed(self, value):
        self.canvas.channel_offset = value
        self.show_graph()

    def on_debug_message(self, msg):
        # Drag 中に show_graph() を呼ばせないため、statusBar だけ更新
        self.statusBar().showMessage(msg)
        
    def apply_stylesheet(self):
        stylesheet = """
        QMainWindow {
            background-color: #ffffff;
        }
        QComboBox, QSpinBox {
            padding: 1px 4px;
            border: 1px solid #ddd;
            border-radius: 3px;
            background-color: #ffffff;
            font-size: 12px;          /* ★ 小さくした */
            font-weight: bold;
            min-height: 18px;         /* ★ 高さを抑える */
        }
        QLabel {
            font-size: 12px;          /* ★ 小さくした */
            font-weight: bold;
            color: #333333;
        }
        QPushButton {
            padding: 4px 8px;        /* ★ ボタンも少し小さく */
            border: 1px solid #999;
            border-radius: 4px;
            background-color: #e8e8e8;
            color: #000000;
            font-weight: bold;
            font-size: 16px;          /* ★ 少し小さく */
        }
        QPushButton:hover {
            background-color: #d0d0d0;
            border: 2px solid #0078d4;
        }
        QPushButton:pressed {
            background-color: #b8b8b8;
        }
        QStatusBar {
            background-color: #f5f5f5;
            color: #333333;
            font-size: 20px;
        }
        """
        self.setStyleSheet(stylesheet)
    
    def select_output_path(self):
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if path:
            self.output_path_label.setText(path)
    
    def load_test_data(self):
        # 任意の .lga を選択
        lga_path, _ = QFileDialog.getOpenFileName(
            self, "Open LGA File", "", "LGA Files (*.lga)"
        )
        if not lga_path:
            return

        lgd_path = Path(lga_path).with_suffix(".lgd")
        if not lgd_path.exists():
            QMessageBox.critical(self, "Error", f"LGD not found:\n{lgd_path}")
            return

        self.current_lga_path = lga_path
        self.current_lgd_path = str(lgd_path)

        # 読んだら即表示
        self.show_graph()

    
    def run_capture(self):
        if not self.clogi_exe.exists():
            QMessageBox.critical(self, "Error", f"clogi.exe not found: {self.clogi_exe}")
            return
        
        output_path = self.output_path_label.text()
        if not output_path or output_path == "test":
            QMessageBox.warning(self, "Warning", "Please select output path")
            return
        
        out_dir = Path(output_path)
        if not out_dir.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
        
        self.statusBar().showMessage("⏳ Capturing...")
        
        self.capture_worker = CaptureWorker(
            self.clogi_exe,
            self.clk_combo.currentIndex(),
            self.trg_type_combo.currentIndex(),
            self.trg_cond_combo.currentIndex(),
            self.trg_sel_spin.value(),
            str(out_dir / "captured")
        )
        self.capture_worker.success.connect(self.on_capture_success)
        self.capture_worker.error.connect(self.on_capture_error)
        self.capture_worker.finished.connect(self.on_capture_finished)
        self.capture_worker.start()
    
    def on_capture_success(self, lga_path, lgd_path):
        self.current_lga_path = lga_path
        self.current_lgd_path = lgd_path
        # QMessageBox.information(self, "Success", "✓ Capture completed successfully")
        # すぐ表示
        self.show_graph()
    
    def on_capture_error(self, error_msg):
        QMessageBox.critical(self, "Error", error_msg)
    
    def on_capture_finished(self):
        self.statusBar().showMessage("Ready")
    
    def load_lgd_config(self, lgd_path):
        """Load .lgd configuration and return sample_rate (Hz)"""
        SAMPLE_RATE_TABLE = {
            0: 100_000_000,   # 100MHz
            1: 50_000_000,    # 50MHz
            2: 25_000_000,    # 25MHz
            3: 16_600_000,    # 16.6MHz
            4: 12_500_000,    # 12.5MHz
            5: 10_000_000,    # 10MHz
            6: 8_300_000,     # 8.3MHz
            7: 5_000_000,     # 5MHz
            8: 3_840_000,     # 3.84MHz
            9: 2_000_000,     # 2MHz
            10: 1_000_000,    # 1MHz
            11: 500_000,      # 500KHz
            12: 100_000,      # 100KHz
            13: 10_000,       # 10KHz
            14: 1_000,        # 1KHz
            15: None          # EXT
        }

        try:
            with open(lgd_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line.upper().startswith("#SYSPARM"):
                        parts = line.split('\t')
                        if len(parts) < 2:
                            continue
                        values = parts[1].split(',')
                        rate_id = int(values[0])
                        sample_rate = SAMPLE_RATE_TABLE.get(rate_id)
                        # print(f"[LGD] Sample Rate ID={rate_id}, sample_rate={sample_rate} Hz")
                        return sample_rate
            return None
        except Exception as e:
            print(f"[LGD] Error reading .lgd file: {e}")
            return None
        
    def load_lga_data(self, lga_path):
        try:
            with open(lga_path, 'rb') as f:
                data = f.read()
            num_samples = len(data) // 4
            samples = struct.unpack(f'<{num_samples}I', data[:num_samples * 4])
            return np.array(samples, dtype=np.uint32)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error reading .lga file: {str(e)}")
            return None
    
    def show_graph(self):
        if not self.current_lga_path or not self.current_lgd_path:
            QMessageBox.warning(self, "Warning", "Please load data first")
            return
        
        if not Path(self.current_lga_path).exists():
            QMessageBox.critical(self, "Error", f"File not found: {self.current_lga_path}")
            return

        data = self.load_lga_data(self.current_lga_path)
        if data is None:
            return

        sample_rate = self.load_lgd_config(self.current_lgd_path)
        if sample_rate is None:
            QMessageBox.critical(self, "Error", "Invalid sample rate in .lgd")
            return

        self.total_samples = len(data)
        # ★ 初回は全サンプルを表示する
        if self.first_show and self.total_samples > 0:
            self.zoom_level = self.total_samples / self.max_display_points
            self.view_offset = 0
            self.first_show = False

        window_size = int(self.max_display_points * self.zoom_level)
        if window_size < 10:
            window_size = 10

        # ★ 範囲チェック
        if self.view_offset < 0:
            self.view_offset = 0
        if self.view_offset > self.total_samples - window_size:
            self.view_offset = max(0, self.total_samples - window_size)

        start = self.view_offset
        end = min(start + window_size, self.total_samples)

        # ★ 間引きしない（PulseView と同じ）
        indices = np.arange(start, end)

        # ★ カーソルを必ず画面内に入れる
        if self.canvas.cursor_enabled:
            span = end - start
            if span > 0:
                # 初回 or どちらかが None → 25% / 75% に配置
                if self.canvas.cursor1_sample is None or self.canvas.cursor2_sample is None:
                    self.canvas.cursor1_sample = start + span // 4
                    self.canvas.cursor2_sample = start + (span * 3) // 4
                else:
                    # どちらかが画面外なら、両方とも 25% / 75% に再配置
                    if not (start <= self.canvas.cursor1_sample < end) or \
                    not (start <= self.canvas.cursor2_sample < end):
                        self.canvas.cursor1_sample = start + span // 4
                        self.canvas.cursor2_sample = start + (span * 3) // 4

        # ★ 間引き
        step = max(1, window_size // self.max_display_points)

        indices = np.arange(start, end, step)

        # ★ 安全クリップ（IndexError 防止）
        indices = indices[indices < self.total_samples]

        display_data = data[indices]
        time = indices / sample_rate

        self.canvas.plot_window(display_data, indices, sample_rate)
        self.canvas.emit_cursor_info()   # ← 追加

    # ===== ズーム・スライド =====
    def zoom_in(self):
        self.zoom_level *= 0.5
        if self.zoom_level < 0.01:
            self.zoom_level = 0.01
        self.show_graph()

    def zoom_out(self):
        self.zoom_level *= 2.0
        if self.zoom_level > 100:
            self.zoom_level = 100
        self.show_graph()

    def zoom_reset(self):
        if self.total_samples > 0:
            self.zoom_level = self.total_samples / self.max_display_points
        else:
            self.zoom_level = 1.0
        self.view_offset = 0
        self.show_graph()

    def slide_left(self):
        window_size = int(self.max_display_points * self.zoom_level)
        if window_size < 10:
            window_size = 10

        delta = int(window_size * 0.2)
        self.view_offset -= delta
        if self.view_offset < 0:
            self.view_offset = 0

        self.show_graph()


    def slide_right(self):
        window_size = int(self.max_display_points * self.zoom_level)
        if window_size < 10:
            window_size = 10

        delta = int(window_size * 0.2)
        self.view_offset += delta

        max_offset = max(0, self.total_samples - window_size)
        if self.view_offset > max_offset:
            self.view_offset = max_offset

        self.show_graph()

    # ===== カーソル ON/OFF =====
    def toggle_cursor(self):
        self.canvas.cursor_enabled = not self.canvas.cursor_enabled

        if self.canvas.cursor_enabled and self.canvas.time is not None:
            # ★ 必ず初期位置をセットする
            t0 = self.canvas.time[0]
            t1 = self.canvas.time[-1]

            c1_t = t0 + (t1 - t0) * 0.25
            c2_t = t0 + (t1 - t0) * 0.75

            self.canvas.cursor1_sample = int(c1_t * self.canvas.sample_rate)
            self.canvas.cursor2_sample = int(c2_t * self.canvas.sample_rate)

        else:
            self.canvas.cursor1_sample = None
            self.canvas.cursor2_sample = None

        self.show_graph()
        self.canvas.emit_cursor_info()

    def zoom_to_cursors(self):
        c1 = self.canvas.cursor1_sample
        c2 = self.canvas.cursor2_sample
        sr = self.canvas.sample_rate

        if c1 is None or c2 is None or sr is None:
            self.statusBar().showMessage("カーソルが2つ必要です")
            return

        left = min(c1, c2)
        right = max(c1, c2)

        # 10% マージン
        margin = int((right - left) * 0.1)
        left = max(0, left - margin)
        right = min(self.total_samples - 1, right + margin)

        new_window = right - left
        if new_window < 10:
            new_window = 10

        # ★★★ 最重要：zoom_level は「間引き率」なので逆数にする
        self.zoom_level = new_window / self.max_display_points
        if self.zoom_level < 0.0001:
            self.zoom_level = 0.0001

        # ★ 表示開始位置
        self.view_offset = left

        self.show_graph()

    def save_current_files(self):
        if not self.current_lga_path or not self.current_lgd_path:
            QMessageBox.warning(self, "Warning", "No data loaded to save")
            return

        # 保存先のファイル名を選択（.lga を基準にする）
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save LGA/LGD",
            "capture.lga",
            "LGA Files (*.lga)"
        )

        if not save_path:
            return

        save_lga = Path(save_path)
        save_lgd = save_lga.with_suffix(".lgd")

        try:
            # LGA コピー
            src_lga = Path(self.current_lga_path)
            src_lgd = Path(self.current_lgd_path)

            save_lga.write_bytes(src_lga.read_bytes())
            save_lgd.write_bytes(src_lgd.read_bytes())

            QMessageBox.information(
                self,
                "Success",
                f"Saved:\n{save_lga}\n{save_lgd}"
            )

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Save failed:\n{str(e)}")

def main():
    app = QApplication(sys.argv)
    window = ClogiAnalyzerApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()