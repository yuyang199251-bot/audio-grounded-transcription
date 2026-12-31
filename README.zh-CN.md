# Audio-Grounded Transcription (`agt`) — 音频实证扒谱与出版级制谱验收工具包

面向真实录音扒谱（钢琴、人声、重叠管乐与室内乐）的**声学取证工具包、多模型交叉校对引擎、LilyPond/MIDI/PDF 硬验收命令行（`agt`）**，并附带可直接安装的 **AI Agent Skill**。

[English README](README.md)

---

## 为什么做这个项目

单模型直出的自动扒谱（AMT）在真实混音中很容易出错：居中人声串进钢琴和弦、低音泛音被误判为内声部触键、分谱与总谱 MIDI 不同步或时值漂移。

本仓库将实战验证过的**音频实证听写工作流**沉淀为可复用的开源 Python 工具与 Agent Skill：

1. **多路信号构建（`signals.py`）**：统一构造原立体声 `stereo`、单声道 `mix`、去人声伴奏 `acc`（`mix - vocals`）、左右声道差 `side`（`(L - R) / 2`，抵消居中人声）与分轨 `instrument`。
2. **多模型匈牙利匹配与可演奏性审计（`agt reconcile`）**：对齐多个转录模型输出（如 ByteDance Kong、Transkun 2.0、Basic Pitch），生成冲突清单，并自动排查交叉手、超八度跨度与同音重叠。
3. **疑难音法医声学取证**：
   - `agt partials`：计入钢琴弦刚度非谐性 $f_h = h f_0 \sqrt{1 + B(h^2 - 1)}$，提取各分音振幅、声道差振幅、左右声道幅度比（dB）与相位差（deg）；
   - `agt attack-corr`：基于高斯背景谱白化与非谐性谐波梳状掩膜的高频音头互相关（支持 `orig` 与 `side` 模式）；
   - `agt slice`：一键切出归一化、可放慢倍速的争议片段 WAV 供人耳或多模态直接精听。
4. **同源制谱硬验收**：
   - `agt verify-lilypond`：校验 LilyPond 编译日志零 warning、零 error 且含 `Success:`；
   - `agt verify-midi`：校验 SMF Type 1 音符起止及 CC64 延音踏板相对真源 JSON 误差 `< 1.5 ms`、无悬空音符，并校验分谱与总谱共享轨字节级一致；
   - `agt verify-pdf`：校验纯矢量谱面（零位图）、字体完整嵌入与物理打印安全边距。

---

## 快速安装与测试

```bash
pip install -e ".[all]"
pytest -v
```

## Agent Skill 使用方法

将 `skills/audio-grounded-transcription/` 复制到你的项目或全局技能目录（如 `.agents/skills/audio-grounded-transcription/`），即可在 Codex、Antigravity 等支持 `SKILL.md` 的 Agent 中直接调用。

---

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
