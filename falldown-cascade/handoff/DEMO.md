# 現場 Demo：通報怎麼展示

## 結論（回答你的問題）

是的：**偵測到跌倒 → 系統立刻通報（POST JSON）**，不要先問 LLM 再決定通不通報。

你要展示的是「視覺判定成功，而且告警資料已經送出去了」。  
正式照護畫面／推播可以是隊友的；若隊友當天還沒接好，你用本資料夾的 `demo_receiver.py` 證明「有通報」即可。

---

## 建議現場畫面（雙視窗）

| 畫面 | 內容 |
|------|------|
| 左 | falldown-cascade：攝像頭／測試影片，出現跌倒框／告警 |
| 右 | 終端機跑 `demo_receiver.py`：跳出 JSON + 嗶一聲 |

旁白可說：

> 視覺模組偵測到跌倒後會立即透過 JSON webhook 通知後端；  
> LLM 與照護介面由其他模組接收這份資料後再處理，不阻擋緊急通報。

---

## 操作步驟（賽前熟練一次）

### 1. 開接收端（右窗）

```powershell
cd c:\Users\User\Desktop\paddle\falldown-cascade
.\handoff\run_receiver.bat
```

應看到：`POST URL : http://127.0.0.1:8787/api/alarm`

### 2. 開偵測 + 通報（左窗）

**方式 A（建議，視覺組腳本）**

```powershell
.\handoff\run_vision_alert.bat
```

**方式 B（CLI）**

```powershell
.\.venv\Scripts\Activate.ps1
falldown-cli stream --source 0 --webhook-url http://127.0.0.1:8787/api/alarm --elder-id sim_elder_01 --camera-id living_room
```

**方式 C（Gradio UI）**

1. 啟動 `run.bat`
2. Webhook URL 填 `http://127.0.0.1:8787/api/alarm` 並套用
3. 可選環境變數 `ELDER_ID` / `CAMERA_ID` 會寫進 JSON

### 3. 先測通路（可不開攝像頭）

```powershell
.\.venv\Scripts\python.exe handoff\send_test_alarm.py
```

右窗應印出 JSON 並嗶一聲。

### 4. 正式 Demo

播預錄跌倒片段或攝像頭安全示範。  
左窗出現 FALL ALARM → 右窗幾乎同時收到 JSON。

---

## 不要做的 Demo 說法

- ❌「先給 AI 想一想再決定要不要救人」  
- ❌ 把未接好的 LLM／完整網站說成你的負責範圍  

---

## 備用：沒有 UI 時用程式碼送測

```python
from falldown_cascade import FallCascade, WebhookNotifier, YoloPoseProvider, PoseC3DClassifier

cascade = FallCascade(
    pose_kpts_provider=YoloPoseProvider(),
    stgcn_classifier=PoseC3DClassifier(),
    notifier=WebhookNotifier(url="http://127.0.0.1:8787/api/alarm"),
)
cascade.process_video("你的測試影片.mp4")
```
