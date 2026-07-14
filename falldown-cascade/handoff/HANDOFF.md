# 視覺偵測組 → 隊友交接說明（通報 / 資料傳輸）

> 視覺組負責：**跌倒偵測 → 一觸發就 POST JSON**。  
> 不負責：照護 UI、LLM、語音、推播畫面、資料庫正式儲存。

---

## 1. 資料流

```text
攝像頭 / 影片
  → falldown-cascade 跌倒偵測
  → 判定告警 (is_alarm)
  → HTTP POST application/json
  → 【你們的接收 API】
```

偵測端**不會等 LLM、不會等人確認**，告警當下就送出。

---

## 2. 請你們提供給視覺組

| 項目 | 說明 | 範例 |
|------|------|------|
| 接收 URL | 完整可打的 http(s) 位址 | `http://127.0.0.1:9000/api/alarm` |
| HMAC secret（可選） | 兩邊相同字串；有填才驗簽 | `demo-shared-secret` |
| 是否需額外欄位 | 若要 `elder_id` / `camera_id`，請先講 | 可第二版再加 |

視覺組會把 URL 寫進偵測設定的 `webhook.url`。

---

## 3. 請求規格

- **Method**: `POST`
- **Path**: 依你們定（建議 `/api/alarm`）
- **Content-Type**: `application/json`
- **User-Agent**: `falldown-cascade-webhook/0.1`
- **可選 Header**: `X-Falldown-Signature: sha256=<hex>`  
  （當偵測端有設定 `secret` 時才會帶）

### Body（偵測端送出）

```json
{
  "event": "fall_alarm",
  "timestamp": 12.32,
  "frame_idx": 308,
  "track_id": 3,
  "bbox": [410.5, 220.1, 580.0, 470.8],
  "bbox_confidence": 0.87,
  "stgcn_action": "Fall Down",
  "stgcn_fall_prob": 0.91,
  "source": "falldown-cascade/0.1.0",
  "detected_at": "2026-07-14T06:30:00+00:00",
  "elder_id": "sim_elder_01",
  "camera_id": "living_room"
}
```

| 欄位 | 型別 | 說明 |
|------|------|------|
| `event` | string | 固定 `fall_alarm` |
| `timestamp` | float | 影片／串流時間（秒） |
| `frame_idx` | int | 幀編號 |
| `track_id` | int | 追蹤 ID |
| `bbox` | float[4] | `[x1,y1,x2,y2]` |
| `bbox_confidence` | float | YOLO 跌倒框信心 |
| `stgcn_action` | string\|null | PoseC3D 動作標籤 |
| `stgcn_fall_prob` | float | 跌倒機率 |
| `source` | string | 送出端版本標記 |
| `detected_at` | string | UTC ISO8601，告警送出時刻 |
| `elder_id` | string | 可選，模擬／約定長者 ID |
| `camera_id` | string | 可選，鏡頭代號 |

### 建議回應

```json
{ "ok": true }
```

HTTP `2xx` 即視為成功。偵測端用背景執行緒送，**請盡快回應**（建議 < 1s），重度處理請自己非同步排隊。

---

## 4. HMAC 驗簽（可選，建議正式環境開）

1. 讀 **原始 body bytes**（不要先 parse 再重新 dump）
2. `HMAC-SHA256(secret, raw_body)` → hex
3. 與 header `X-Falldown-Signature` 去掉 `sha256=` 後比對

偽代碼：

```python
import hmac, hashlib

expected = hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
provided = header.removeprefix("sha256=")
assert hmac.compare_digest(expected, provided)
```

---

## 5. 你們收到後可以做什麼（視覺組不管）

- 寫進 DB / 事件時間軸  
- 照護介面跳出告警  
- 丟給 LLM 做摘要、家屬推播文案  
- 語音模組二次確認  

視覺組只保證：**跌倒 → JSON 有送到你們的 URL**。

---

## 6. 本地對接測試（不等攝像頭）

視覺組可先開測試接收端：

```bash
python handoff/demo_receiver.py
```

或你們直接起自己的 API，把偵測 UI 的 Webhook 指向該 URL，用 UI「測試發送」或真跌倒片段驗證。

---

## 7. 聯絡／變更

欄位若要改版（例如加 `elder_id`），請先更新本文件再改偵測端，避免 Demo 當天格式不一致。
