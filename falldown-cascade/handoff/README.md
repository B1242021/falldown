# 視覺組交接包

## 你的範圍（已實作）

1. **跌倒偵測** — `falldown-cascade`
2. **告警立刻通報** — 偵測到 `is_alarm` 就 `POST` JSON（不等 LLM）
3. **資料傳輸** — HTTP webhook + JSON（可選 HMAC）

## 檔案

| 檔案 | 用途 |
|------|------|
| `HANDOFF.md` | 給隊友：怎麼收 JSON |
| `DEMO.md` | 現場怎麼展示通報 |
| `demo_receiver.py` / `run_receiver.bat` | 本地／Demo 接收端（只印 JSON） |
| `run_vision_alert.py` / `run_vision_alert.bat` | 攝像頭偵測 + 立刻通報 |
| `send_test_alarm.py` | 不開攝像頭，測通報通路 |
| `settings.example.env` | URL／elder_id 等設定範例 |

## 快速跑通

```powershell
# 視窗 A
.\handoff\run_receiver.bat

# 視窗 B — 只測通報
.\.venv\Scripts\python.exe handoff\send_test_alarm.py

# 視窗 B — 攝像頭正式流程
.\handoff\run_vision_alert.bat
```

或 CLI：

```powershell
falldown-cli stream --source 0 --webhook-url http://127.0.0.1:8787/api/alarm --elder-id sim_elder_01 --camera-id living_room
```

隊友就緒後，把 `WEBHOOK_URL` 改成他們的 API 即可。
